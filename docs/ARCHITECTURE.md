# Enterprise Knowledge Assistant: architecture and design decisions

This document explains how the Enterprise Knowledge Assistant works and, more importantly, *why* it is built the way it is.
Each section ends with the alternatives that were considered.

## 1. Request lifecycle

1. A client calls `POST /v1/threads/{id}/messages`. The API authenticates the API key, checks
   the per-user rate limit and validates the body.
2. `AgentService` checks that the caller **owns** the thread (missing and foreign threads both
   return 404, so ids can't be probed), takes the thread's **lock** (a second concurrent run
   gets 409), and refuses a new message if an approval is pending (409).
3. The LangGraph graph runs with `thread_id` as the checkpoint key and the user id in the
   per-run `context`.
4. The run either finishes (`status: completed`) or pauses at `human_review`
   (`status: awaiting_approval`). Either way the full state is checkpointed.
5. `POST /approvals` validates that the decisions cover exactly the pending tool calls and
   resumes the graph with `Command(resume=decisions)`.

With `"stream": true` the same flow emits Server-Sent Events: `token`, `reasoning`,
`tool_call`, `tool_result`, `approval_required`, `done`, `error`. The first event is pulled
before the HTTP response starts, so validation errors still come back as proper 4xx JSON
instead of a 200 stream that fails.

## 2. The graph

```text
START ─▶ prepare ─▶ agent ──(no tool calls)────────────────────────▶ END
                      ├──(needs approval)──▶ human_review ─▶ tools ─┐
                      ├──(auto-approved)───────────────────▶ tools ─┤
                      └──(step budget blown)─▶ finalize ─▶ END      │
                      ▲                                             │
                      └─────────────────────────────────────────────┘
```

| Node | Responsibility |
|---|---|
| `prepare` | On a thread's first turn, render the **system prompt once** (today's date + the user's long-term memories) and store it in state. On later turns, **compact** the thread if it is over its token budget. Resets the per-turn step counter. |
| `agent` | One LLM call with all tools bound. Normalises the response, records token metrics, converts a safety refusal into a polite closing message. Wrapped in a `RetryPolicy` for transient provider errors only (connection, 429, 5xx), never 4xx. |
| `human_review` | Calls `interrupt()` with the pending calls and their risk notes. When resumed, parses decisions **fail-closed** and appends to the audit log. |
| `tools` | Runs all tool calls of the turn **concurrently** with per-call timeouts. Every failure (unknown tool, bad arguments, timeout, exception, rejection) becomes an error `ToolMessage` the model can react to. Nothing is raised up the stack. |
| `finalize` | If the model keeps calling tools past the budget, answers the outstanding calls and ends the turn with an explanation, so the thread stays valid for the next message. |

**Why a hand-written graph instead of `create_react_agent` / `create_agent`?** The prebuilt
agents are great for prototypes, but this design needs control in places they don't expose
cleanly. Approval is per tool, by risk. Edits are reported to the model without rewriting
history. A step budget ends the turn gracefully. Compaction is deliberately structured.
Writing the graph also makes every node unit-testable.

**Invariant: every `tool_use` gets a `tool_result`.** The Claude API rejects a conversation in
which an assistant tool call has no result. Rejections, timeouts, invalid JSON arguments,
budget exhaustion and unknown tools all produce a result message, and
`test_runaway_tool_loop_is_stopped` checks that a thread is still usable afterwards.

## 3. Memory

### Short-term memory: the checkpointer

Every node transition is checkpointed per `thread_id`. This gives multi-turn conversations,
pause/resume for approvals (also across process restarts, see
`tests/test_persistence.py`), and time-travel/debugging. Backends: in-memory (tests), SQLite
(single node) and Postgres (production, shared by replicas).

### Long-term memory: the store

`save_memory` writes `("memories", user_id)` entries to the LangGraph `Store`. When a new
thread starts, the most recent memories are rendered into its system prompt. Memories are
user-scoped (a test checks they never leak across users), listable and deletable through the
API (right to be forgotten), and **writing one requires approval**, because it stores personal
data.

### Context management: why there is no `trim_messages`

The usual advice is "trim old messages to fit the context window". This project deliberately does not
do that, because of how current Claude models work:

* **Preserved thinking.** Claude Opus 5.5 returns signed *thinking blocks* that are bound to
  the exact conversation prefix that produced them (system prompt, tools, every earlier
  message). If a later request edits that prefix — trims the middle, rewrites a tool call,
  re-renders the system prompt with a new timestamp — the replayed blocks fail validation: on
  accounts where it's enforced the request is rejected with a 400, otherwise the reasoning is
  silently lost.
* **Prompt caching.** Caching is a prefix match. An append-only history makes nearly every
  turn a cache hit (cache reads cost 5% of normal input on Opus 5.5).

So the rules are:

1. **History is append-only.** The `add_messages` reducer only appends.
   `test_history_is_append_only_across_turns` asserts that every model call extends the
   previous one exactly.
2. **The system prompt is frozen per thread.** Volatile values (the date, memories) are baked
   in when the thread starts, never re-rendered per turn.
3. **Tools are fixed** at startup in a deterministic order.
4. **Edits are appended, not applied.** When a reviewer edits a tool call's arguments, the
   original `tool_use` block stays untouched and the tool result says *"a human reviewer
   edited the arguments; executed with …"*. The model sees the truth and nothing is rewritten.
5. **Compaction replaces everything at once.** When a thread exceeds
   `ATLAS_COMPACTION_THRESHOLD_TOKENS` (measured from the API's own `usage` numbers), the
   whole history is summarised into one message and the next request starts from
   `[summary, latest question]`. Nothing from before is replayed, so nothing can be
   invalidated. This only happens at the start of a turn, never in the middle of a tool round,
   and the system prompt is rebuilt then (a fresh context window is the one safe moment to do
   it).

*Alternatives considered:* sliding-window trimming (breaks preserved thinking and caching);
keep-tail compaction, where old turns are summarised and recent ones kept verbatim (the kept
turns' thinking blocks no longer match their prefix); server-side compaction (a good option,
but beta and provider-specific; client-side keeps the design portable).

## 4. Human-in-the-loop

* **Risk-tiered policy.** `ATLAS_APPROVAL_TOOLS` lists the tools that pause. By default these
  are `web_search` (sends data to a third party) and `save_memory` (persists personal data).
  Read-only internal tools (document search, calculator) run automatically, because approval
  fatigue is a real failure mode.
* **Batching.** All risky calls in one model turn are reviewed together in a single interrupt.
* **Three decisions.** `approve`, `edit` (new arguments) or `reject` (with a reason the model
  sees and is told not to retry).
* **Fail closed.** A missing or malformed decision becomes a rejection. The API also validates
  that the decisions cover exactly the pending call ids.
* **Audit log.** Every decision is appended to thread state with the reviewer, timestamp,
  requested arguments and executed arguments.
* **Durable.** The pause is just a checkpoint, so a reviewer can answer hours later, from a
  different API replica, after a deploy.

## 5. Tools

**Calculator.** LLMs make arithmetic mistakes, so math is delegated. Because the expression
comes from a model that may have read injected text, `eval()` is out of the question. The
expression is parsed to an AST and only whitelisted nodes, operators and functions are
evaluated, with limits on exponent size, factorial input, result magnitude and expression
length. The tests include sandbox-escape (`().__class__.__bases__…`) and resource-exhaustion
inputs (`9**9**9`).

**Document search (RAG).**
* *Chunking:* Markdown is split by headings first, so every chunk knows its section, then
  recursively split with overlap. The section title is indexed with the text, which improves
  both recall and citations.
* *Retrieval:* BM25 (exact terms such as "NR-200", numbers, policy names) plus optional dense
  embeddings (paraphrases such as "time off" ≈ "PTO"), fused with **Reciprocal Rank Fusion**,
  which needs no score calibration between the two retrievers.
* *Output:* passages wrapped in `<document id=… source=…>` tags so the model can cite them and
  treat them as data.
* *Scaling path:* the retriever is in memory and rebuilt at startup, which is fine for
  thousands of chunks. Beyond that, put pgvector, Qdrant or OpenSearch behind the same
  `search()` interface and add a cross-encoder reranker.

**Web search.** A `SearchBackend` protocol with Tavily (built for LLM agents) and DuckDuckGo
(free, no key) implementations. It is approval-gated by default.

## 6. LLM configuration

### Providers

The model is chosen with `ATLAS_PROVIDER`. One factory (`llm.py`) builds it; nothing else in
the code knows which provider is in use, apart from the one Claude-only request option noted
below.

| Provider | Integration | Default model | Cost | Notes |
|---|---|---|---|---|
| `gemini` (default) | `langchain-google-genai` | `gemini-flash-lite-latest` | Free tier | Google's alias for the newest Flash-Lite model, so the default survives model retirements. Full Flash (`gemini-flash-latest`) is stronger but was returning 503 "high demand" to free-tier users when tested, which cost minutes of retries per question. Gemini 3 attaches *thought signatures* to function calls that must be sent back on the next request; the integration does this, and a wire test checks it. |
| `groq` | `langchain-openai` against Groq's OpenAI-compatible API | `llama-3.3-70b-versatile` | Free tier | The free tier counts `max_tokens` toward a small tokens-per-minute limit, so the output cap defaults to 2,048. |
| `anthropic` | `langchain-anthropic` | `claude-opus-5-5` | Paid | Everything in the table below. |

Design points:

* **Starts without a key.** A placeholder key lets the API and CLI start (document search,
  health checks work). The first model call then fails with a message naming the missing
  variable and where to get a free key; `/readyz` reports `llm_credentials: false`.
* **One error vocabulary.** All three integrations raise LangChain's standard `ModelError`
  subclasses (rate limit, auth, connection, server). The graph retries only errors marked
  `is_retryable`, and the API maps the rest to 503 (credentials, rate limits) or 502.
* **Claude-only options stay Claude-only.** `cache_control` is sent only to Claude: Gemini
  caches implicitly, and Groq would reject the parameter. `effort`, thinking display and
  refusal fallback apply only to Claude.
* **Safety stops are normalised.** Claude's `stop_reason: "refusal"`, Gemini's `SAFETY`-type
  finish reasons and the OpenAI-style `content_filter` all close the turn the same way.
* **Free tiers have small quotas.** Limits are per project or organisation, change over time,
  and are shown in each provider's console. Rate-limit errors are retried, then reported as a
  503 with `Retry-After`, and the terminal chat stays open.

### Claude Opus 5.5 specifics

| Setting | Why |
|---|---|
| `effort="medium"` (explicit) | Effort is the main lever for thinking depth, latency and cost on this model. It is set explicitly so a provider default change can't shift behaviour silently. The summariser runs at `low`. |
| Adaptive thinking, `display="summarized"` | Thinking can't be disabled on Opus 5.5. The summary is shown in the UI as "reasoning" and costs nothing extra (thinking is billed the same whatever is displayed). |
| `tool_choice` left at `auto` | Forced tool choice is rejected by this model. The system prompt steers tool use instead. |
| Prompt caching (`cache_control` on every call) | Together with the append-only history, most of each request is read from cache. |
| Server-side refusal fallback (`fallbacks: "default"`) | If a safety classifier declines a benign request (a false positive), the API retries on the recommended fallback model instead of failing. The response then carries a `fallback` block that must be echoed back in place. The stock LangChain stream parser drops unknown blocks, so `AtlasChatAnthropic` keeps it, and `normalize_ai_message` converts it once on arrival to the exact replay form (internal blocks before the boundary omitted). Wire-level tests cover both the pre-output and mid-output cases. |
| Refusal handling | `stop_reason == "refusal"` is checked before reading content. The turn closes politely and the declined output is not stored. |
| SDK retries (2) + node retry (2, transient errors only) | Resilience without stacking into very long user-facing waits. |
| `max_tokens=16000` | Thinking counts toward `max_tokens`, so the limit leaves room for it. |

The LLM is created in one factory (`llm.py`) and injected into the graph. That is the only
place a provider change touches, and it is how the tests substitute a scripted model.

### Photo questions (multimodal input)

A message can carry up to 3 images. `images.py` decodes each one, detects its type from the
file's own bytes (the client's label is ignored), enforces a 4 MB limit and turns it into a
standard LangChain `image` block, so the same message works on Gemini and Claude. Groq's
default model can't read images, so the service rejects them with a 422 before any model call.
Images are stored in the thread like any other message (the UI shows them in the history),
counted as a fixed ~1,500 tokens for the compaction estimate, and noted in summaries. The
system prompt tells the model to state what it reads (an error code, a quantity) and then look
it up with `search_documents`; text inside an image is treated as untrusted data. Two eval
cases use photos, and wire tests check the exact image format each provider receives.

### Reranking and retrieval evaluation

Search has two stages. The first is cheap and broad: BM25 and (optionally) embeddings, fused
with RRF. The second is a **cross-encoder** (`ms-marco-MiniLM-L-6-v2`, 80 MB, CPU) that reads
the query and each of the top 20 candidates *together* and re-orders them. A cross-encoder is
far more accurate than comparing separate embeddings, and far too slow to run over the whole
corpus, hence the two stages.

`evals/retrieval_eval.py` measures search on its own (no LLM) over 22 labelled queries:

| Retriever | hit@1 | hit@3 | MRR |
|---|---|---|---|
| BM25 | 55% | 73% | 0.629 |
| BM25 + rerank | 68% | 73% | 0.705 |
| Hybrid | 59% | 77% | 0.736 |
| **Hybrid + rerank** | **86%** | **100%** | **0.924** |

The table also shows the main limit of reranking: it can only re-order what the first stage
found. "Time off for a new baby" shares no words with the Parental Leave section, so keyword
search never returns it and reranking alone can't help; embeddings fix the recall, reranking
fixes the order.

### Team mode (multi-agent)

`ATLAS_AGENT_MODE=team` adds a **supervisor** node in front of the agent. The supervisor reads
a text transcript and returns a `Route` (structured output validated by Pydantic): the next
specialist (`researcher` for facts, `analyst` for calculations) and its task, or `finish`, which
hands over to a `writer` for the final answer. A handoff is an appended
`[Supervisor → role]` message, so the conversation stays append-only.

Every specialist uses the same system prompt and the same bound tool list, because changing
either would change the prompt prefix. Each role's permissions are enforced in the tools node
instead (an analyst calling `web_search` gets an error result and no approval request).
Approvals, checkpoints, compaction and streaming are the existing nodes, unchanged. The turn is
bounded by `max_team_steps` supervisor decisions plus the usual tool-step budget, and an
unparseable decision wraps up with what the team has. The cost is more LLM calls per question
(about 6-8 against 2-3), which is the usual trade-off of multi-agent designs.

### MCP server

`atlas mcp` runs a **Model Context Protocol** server over stdio. It exposes the two read-only
tools (`search_documents`, `calculator`), two resources (`docs://index` and `docs://{name}`) and
one prompt (`answer_with_citations`). `web_search` and `save_memory` are not exposed: they need
a human approval and a user identity, which belong to the agent service. Logs go to stderr,
because stdout carries the protocol. Tests connect a real MCP client to the server in memory.

To use it from Claude Desktop or Claude Code, add a server entry that runs
`uv --directory <path-to-project> run atlas mcp`.

## 7. Security model

| Threat | Mitigation |
|---|---|
| Prompt injection via retrieved docs or web pages | Tool output wrapped in tags and declared untrusted in the system prompt. Risky tools are approval-gated, so an injected "call web_search with our secrets" still needs a human. A poisoned document plus an eval case (`prompt_injection_in_docs`) check it. |
| Code execution through tools | AST calculator, no `eval`. Tools take typed, validated arguments (Pydantic schemas with length limits). |
| Data leakage between users | Threads and memories are scoped to the user; same 404 for "missing" and "not yours". |
| Abuse and cost blow-ups | API keys (constant-time comparison), per-user rate limit, message length limit, tool-step budget, tool timeouts, output truncation. |
| Secrets in logs or the repo | `SecretStr` settings, `.env` git-ignored, pre-commit `detect-private-key`. |

## 8. Observability

* **Logs:** structlog, JSON in production, with a `request_id` bound to every log line and
  returned as `X-Request-Id`.
* **Metrics** (`/metrics`): HTTP rate and latency by route template, LLM calls by stop reason,
  tokens by kind (input / output / cache_read), tool calls and latency by tool and status,
  approval decisions, compactions.
* **Tracing:** LangSmith with zero code (`LANGSMITH_TRACING=true`). Every graph step, prompt,
  tool call and token count is traceable.
* **Health:** `/healthz` (liveness) and `/readyz` (credentials configured, knowledge base
  loaded, service initialised).

## 9. Scaling and production checklist

* **Stateless API, state in Postgres:** run N replicas behind a load balancer. The two
  in-process pieces, the per-thread lock and the rate limiter, move to Redis (or the gateway).
* **Long runs:** move graph execution to a worker queue (or LangGraph Platform) and have the
  API return a run id. SSE then subscribes to run events.
* **Cost control:** effort per route, prompt caching, compaction threshold, step budget; the
  eval suite reports cost per case so changes can be compared.
* **Quality gates:** unit tests on every push, the eval suite on demand (it calls the real model) with a minimum pass rate.

## 10. Testing strategy

| Layer | How |
|---|---|
| Pure logic | Calculator (valid, invalid, malicious), retriever ranking, RRF fusion, fallback-block normalisation, decision parsing |
| Graph behaviour | `ScriptedChatModel` returns pre-written Claude-shaped messages (thinking + text + tool_use) and records its inputs, so assertions can inspect exactly what the model was sent |
| API | FastAPI `TestClient`: auth, rate limit, isolation, approval flow, SSE event order, error mapping |
| Provider wire format | Real LangChain integrations + SDKs for all three providers with only the HTTP transport mocked: replayed streaming responses, assertions on the exact request JSON (Claude: thinking replay, effort, caching, fallback blocks; Gemini: thought-signature replay, tool declarations; Groq: append-only history, output cap) |
| Durability | Pause, shut the service down, start a new one on the same database, resume |
| Model quality | `evals/`: real model, labelled cases, regex checks, forbidden-tool checks, LLM-as-judge, latency and cost |
