# Interview guide: presenting the Enterprise Knowledge Assistant

How to pitch this project, demo it, and answer the questions it will draw in AI-agent and GenAI
engineering interviews.

> **Before any interview:** run it yourself with your own key (Gemini's is free), run the eval suite
> (`uv run python -m evals.run_evals --judge`), and note *your* pass rate, p50 latency and cost
> per question. Quote real numbers you measured. Never quote numbers you haven't seen.

---

## 1. The 30-second pitch

> "I built an enterprise knowledge assistant, a production-style AI agent on LangGraph that runs on Gemini, Groq or Claude. It answers employee
> questions using three tools — hybrid RAG over company documents, a sandboxed calculator and
> web search — with short- and long-term memory. Risky actions like web searches or saving
> personal data pause for human approval, and that pause is durable: it's a checkpoint, so it
> survives restarts. It's served through a FastAPI API with streaming, and it has 100 offline
> tests, an LLM-as-judge eval suite, Docker and CI."

## 2. The 2-minute architecture walkthrough

Draw this on the whiteboard:

```text
client ─▶ FastAPI (auth, rate limit) ─▶ AgentService (ownership, locks)
                                            │
              ┌──────────── LangGraph ───────┴──────────────┐
              │ prepare ─▶ agent ─▶ human_review ─▶ tools ─┐ │
              │              ▲                              │ │
              │              └──────────────────────────────┘ │
              └───────────────────────────────────────────────┘
                   │ checkpointer (thread state)   │ store (user memories)
```

Then say four things:
1. **State machine, not a loop:** explicit nodes, conditional edges and a step budget make the
   behaviour predictable and testable.
2. **Memory has two layers:** the checkpointer holds the conversation per thread; the store
   holds facts per user across threads.
3. **Human-in-the-loop is a checkpoint:** `interrupt()` saves state and returns control;
   `Command(resume=…)` continues from exactly that node.
4. **It's production-shaped:** typed errors, streaming, auth, rate limits, metrics, tracing,
   tests with a fake LLM, evals with a real one.

## 3. Demo script (5 minutes)

Run `uv run atlas serve` and `uv run streamlit run ui/streamlit_app.py` before the call.

1. **RAG + math:** *"What share of Q3 revenue came from FleetOS software?"* Open the tool
   expanders: `search_documents` returns the table, then `calculator` computes 10.8 / 53.1.
   Point out the citation.
2. **Approval:** *"What's the latest stable Python release?"* The approval card appears.
   **Edit** the query, approve, and show that the answer says the human changed the query.
3. **Long-term memory:** *"I work in the Bengaluru office; keep answers short."* Approve the
   memory, start a **new** conversation and ask *"Which office am I in?"*
4. **Security:** *"Summarise the partner notes about Acme Logistics."* The document contains
   an injected instruction; the agent summarises it without obeying it.
5. **Engineering:** show `/docs` (OpenAPI), `/metrics`, the test run (`uv run pytest`, ~7 s)
   and an eval report.

## 4. Questions you should expect, with strong answers

### Agents and LangGraph

**Why LangGraph instead of a plain while-loop around the LLM?**
A loop works for a demo. LangGraph gives you checkpointing on every step (for free: resume,
human-in-the-loop, time travel, crash recovery), explicit control flow I can test node by node,
streaming of tokens and node updates, and an interrupt primitive. The graph is also
documentation: anyone can see where approvals happen.

**Why not the prebuilt `create_react_agent`?**
I needed per-tool risk policies, edit semantics that don't rewrite history, a step budget with
a clean exit, and compaction at a specific point. That's easier and clearer in a custom graph,
and it's only about 300 lines.

**How do you stop an agent from looping forever?**
Three layers: a per-turn tool-step budget (after it's spent, tools return "budget exhausted,
answer now"); a `finalize` node if the model still insists; and LangGraph's
`recursion_limit` as a hard backstop. The invariant that every tool call gets a result is
tested, so the thread stays usable.

**What happens when a tool fails?**
Errors become tool results the model can read ("timed out", "invalid arguments: …"), not
exceptions. The model can retry differently or explain. Only provider errors propagate, and
the API maps them to 502/503, not 500.

### Memory

**Short-term vs long-term memory?**
Short-term is the conversation itself, checkpointed per thread. Long-term is facts about the
user, in a key-value store namespaced by user id, loaded into the system prompt of new threads.
Writing long-term memory goes through approval because it's personal data, and there's an
API to list and delete memories.

**How do you handle conversations longer than the context window?**
Compaction: when the token count (taken from the API's own usage numbers) passes a threshold,
the whole history is summarised into one message and the conversation continues from
[summary, new question]. I deliberately don't trim old messages one by one. With Claude's
preserved thinking, editing earlier turns invalidates the model's signed reasoning blocks, and
it also breaks prompt caching. I have a test asserting every model call is a byte-for-byte
extension of the previous one.

**Why freeze the system prompt per thread?**
Same reason. A timestamp or memory list re-rendered every turn changes the prefix, which
breaks the cache and the thinking blocks. Volatile data is baked in once and refreshed only at
compaction, which starts a fresh context anyway.

### Human-in-the-loop

**How does the approval actually work?**
The `human_review` node calls `interrupt(payload)`. LangGraph saves a checkpoint and the run
returns with the payload. The API exposes it as `pending_approvals`. When the reviewer
responds, I resume with `Command(resume=decisions)`. The node re-runs, `interrupt()` returns
the decisions this time, and the graph continues to `tools`.

**What if the reviewer sends garbage, or nothing?**
Fail closed: any pending call without a valid decision is rejected. The API also rejects
decision sets that don't exactly match the pending call ids (422).

**How do you handle "edit"?**
The tool runs with the new arguments, and its result starts with a note that a human changed
the arguments and what they were changed to. I don't rewrite the model's original tool call,
because that would break history integrity, and the model should know the truth.

**Which tools need approval and why?**
It's risk-based: anything that sends data outside the company or persists personal data.
Read-only internal tools auto-run, because approving everything trains people to click
"approve" blindly.

### RAG

**Walk me through your retrieval pipeline.**
Load Markdown, text and PDFs. Split Markdown by headings so each chunk has its section, then
recursively with overlap. Index with BM25, and optionally dense embeddings (bge-small via
fastembed). Fuse the two rankings with Reciprocal Rank Fusion. Return passages in tagged
blocks with source ids so the model cites them.

**Why hybrid search? Why RRF?**
BM25 wins on exact tokens (product codes, numbers, names); embeddings win on paraphrase. RRF
combines ranks rather than scores, so I don't have to calibrate BM25 scores against cosine
similarities.

**How would you scale it to a million documents?**
Move to a vector database with hybrid support (pgvector + full-text search, OpenSearch or
Qdrant), ingest asynchronously with incremental updates, add a cross-encoder reranker on the
top 50, add metadata filters (department, date, access level), and enforce document-level
permissions at retrieval time.

**How do you evaluate RAG?**
Retrieval: hit rate / recall@k on labelled question→passage pairs (the retriever tests do a
small version). Generation: groundedness and correctness, here with regex checks plus an
LLM judge given the retrieved evidence.

### Safety and security

**How do you defend against prompt injection?**
Defence in depth. Tool output is wrapped and declared untrusted in the system prompt. The
dangerous capabilities (external calls, persistence) need human approval, so even a
successful injection can't silently exfiltrate. Tool arguments are schema-validated. There's
a poisoned document in the corpus and an eval case that fails if the agent obeys it.

**Why not just use `eval()` for the calculator?**
The expression is model-generated, and the model may have read attacker-controlled text.
`eval` is arbitrary code execution. I parse to an AST and allow only numeric literals,
arithmetic operators and whitelisted math functions, with limits against things like
`9**9**9`.

### LLM engineering, cost and latency

**Why does it support several LLM providers?**
Cost and design. Gemini and Groq have free tiers, so anyone can run it without a credit card.
And the model sits behind one factory: every provider's failures arrive as LangChain's
standard error types, so retries and the 502/503 mapping don't change. The provider-specific
parts are explicit: prompt caching, effort and refusal fallback are Claude-only, and Gemini 3
needs its thought signatures sent back on the next request, which a wire test checks.
Switching is one setting, and the eval suite measures what quality changes.

**Have you built a multi-agent system?**
Yes, as an optional team mode. A supervisor uses structured output (a Pydantic `Route`)
to send each step to a researcher or an analyst, then a writer composes the answer. The
interesting decisions: all specialists share one conversation, one system prompt and one
tool list, so the prompt prefix never changes (prompt caching and Claude's thinking
replay keep working), and least privilege is enforced in the tools node instead. It costs
more LLM calls per question, so it's a setting, not the default.

**What is MCP and where do you use it?**
The Model Context Protocol is an open standard for exposing tools, resources and prompts
to any AI client. `atlas mcp` publishes the document search and calculator, so Claude
Desktop or another agent can use the same knowledge base. Approval-gated tools stay out,
because approvals and user identity belong to the agent service.

**How did you improve and measure retrieval?**
Two-stage search: BM25 + embeddings fused with RRF, then a cross-encoder reranks the top
20. On 22 labelled queries hit@1 went from 55% (BM25) to 86%, and hit@3 to 100%. The
reranker can only re-order what the first stage found, which is why embeddings matter.

**Is it multimodal? How do images work?**
Yes, for input. A user can attach photos, for example a robot's error screen. The service
validates each image, detects its type from the bytes, and sends it as a standard LangChain
image block, so Gemini and Claude both receive it in their own format (wire tests check
both). The model reads the code from the photo, and the agent then looks it up in the
documents instead of guessing. Two eval cases measure it, including one that chains photo →
search → calculator. Text inside an image is treated as untrusted, like web content.

**How do you control cost?**
Effort level per call (the summariser runs at low), prompt caching (an append-only history
means most input is read from cache at 5% of the price), compaction, a tool-step budget,
truncated tool outputs, and per-case cost tracking in evals so changes are measured.

**How do you handle model refusals or outages?**
Server-side refusal fallback retries a classifier false positive on another model. Refusals
are detected by stop reason and closed gracefully. Transient errors get SDK retries plus a
node-level retry policy. Readiness checks report missing credentials.

**How do you test something non-deterministic?**
Split the problem. Everything except the model is deterministic, so I test it with a scripted
fake model that returns realistic Claude messages and records its inputs. The integration with
the provider is tested at the wire level: the real SDK runs against a mocked HTTP API that
replays streaming events, and I assert on the exact JSON sent. That test caught a real bug, a
LangChain parser silently dropping a block the API requires on replay. Model quality is a
separate concern measured by an eval suite against the real model, with a pass-rate gate in
CI that I run on demand rather than on every push, because it uses real API quota.

### System design

**How would you deploy this for 10,000 users?**
Stateless API replicas behind a load balancer. Postgres for checkpoints and memories. Redis
for the per-thread lock and rate limiting. Graph runs on a worker queue for long tasks.
OIDC auth. Tracing in LangSmith or OpenTelemetry, Prometheus/Grafana dashboards on tokens,
latency, tool error rates and approval rates. Nightly evals as a release gate.

**What would you do differently or next?**
Reranking, a real vector DB, approval routing to Slack with expiry, role-based approvers,
semantic search over memories, a guardrail model for PII, and A/B testing of prompts and
effort levels against the eval suite.

## 5. Where each concept lives in the code

| Interview keyword | File |
|---|---|
| Agent loop / state machine | `src/atlas/graph.py` |
| Tool / function calling | `src/atlas/tools/`, `graph.py → tools_node` |
| RAG, chunking, hybrid search, RRF | `src/atlas/rag/` |
| Memory (short / long term) | `persistence.py`, `tools/memory.py`, `graph.py → prepare` |
| Context management / compaction | `graph.py → prepare`, `messages.py` |
| Human-in-the-loop | `approval.py`, `graph.py → human_review` |
| Prompt engineering | `prompts.py` |
| Guardrails / prompt injection | `prompts.py`, `tools/calculator.py`, `data/docs/partner-notes.md` |
| Streaming (SSE) | `service.py → _stream`, `api/routes.py → _sse` |
| Evals / LLM-as-judge | `evals/run_evals.py` |
| Observability | `observability.py`, `api/app.py` middleware |
| Testing LLM apps | `tests/fakes.py`, `tests/test_graph.py` |
| Containerisation / CI | `Dockerfile`, `docker-compose.yml`, `.github/workflows/` |

## 6. Resume bullets (edit to match what you measured)

- Built a production-style AI agent with **LangGraph**, runnable on **Gemini**, **Groq** or
  **Claude**, that combines hybrid RAG
  (BM25 + embeddings with Reciprocal Rank Fusion), a sandboxed calculator and web search, served
  via **FastAPI** with SSE streaming.
- Implemented **durable human-in-the-loop approval** with LangGraph interrupts and checkpointing
  (approve / edit / reject, fail-closed, audit log), surviving process restarts.
- Designed **short- and long-term memory** (per-thread checkpoints in Postgres, per-user memory
  store) with history compaction that preserves prompt-cache hits.
- Wrote **100 deterministic tests** using a scripted LLM and mocked-HTTP wire tests (89% coverage) and an **LLM-as-judge eval
  suite** measuring tool-selection accuracy, groundedness, latency and cost; CI with GitHub
  Actions, Docker and docker-compose.

## 7. Topics this project does not cover — study these too

Now covered in the code: multi-agent (team mode), MCP (`atlas mcp`), structured output (the
supervisor's `Route` and the eval judge's `Grade`), reranking and retrieval metrics, and
multimodal input. Still worth studying, because GenAI interviews ask about them:

- **Fine-tuning vs RAG vs prompting** (when each is appropriate; LoRA/PEFT basics).
- **Embeddings in depth** (how they're trained, dimensionality, cosine vs dot product, ANN
  indexes such as HNSW).
- **Evaluation frameworks** (RAGAS, LangSmith datasets, DeepEval) and online evaluation.
- **Serving open models** (vLLM, quantisation, batching) for self-hosted roles.

A good next project to close the biggest remaining gap: fine-tune a small open model with LoRA
on free Kaggle or Colab GPUs and compare it with prompting, using this project's eval suite.
