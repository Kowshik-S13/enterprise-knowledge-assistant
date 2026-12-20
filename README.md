# Enterprise Knowledge Assistant — a production-grade LangGraph agent

**Enterprise Knowledge Assistant** is a research assistant for a (fictional) robotics company, Northwind Robotics. It
answers employee questions by combining **three tools** — internal document search (RAG), a
safe calculator and web search — with **short- and long-term memory** and a
**human-approval step** for risky actions. It ships as an HTTP API with streaming, a terminal
client and a web UI, and comes with tests, an evaluation suite, Docker and CI.

It runs on **Google Gemini's free tier** by default (no credit card needed) and switches to
**Groq** (also free) or **Claude** with one setting.

The code uses the short internal name `atlas`: the Python package, the `atlas` command and the
`ATLAS_` settings.

An abridged, illustrative terminal session:

```text
you>   How much did revenue grow from Q2 to Q3, and how does that compare with the AMR market?

  → search_documents({"query": "Q2 Q3 2026 total revenue"})        auto-approved (read-only)
  → calculator({"expression": "(53.1 - 46.8) / 46.8 * 100"})       auto-approved
  → web_search({"query": "autonomous mobile robot market growth"})  ⏸  needs approval
     ┌ Approval required ──────────────────────────────────────────┐
     │ web_search — sends the query to an external search provider │
     └─────────────────────────────────────────────────────────────┘
     [a]pprove / [e]dit / [r]eject: a

assistant> Revenue grew 13.46% quarter over quarter ($46.8M → $53.1M) [financials-fy2026.md] …
```

## Highlights

| Area | What's implemented |
|---|---|
| **Agent orchestration** | Custom LangGraph `StateGraph` (not a prebuilt agent): `prepare → agent → human_review → tools → agent`, with a step budget and a clean `finalize` path |
| **Tools** | Hybrid **RAG** (BM25 + optional embeddings, fused with Reciprocal Rank Fusion, optional **cross-encoder reranking**, section-aware chunking, citations; measured with hit@k and MRR) · **AST-sandboxed calculator** (no `eval`, DoS limits) · **web search** (Tavily or DuckDuckGo) · `save_memory` |
| **Human-in-the-loop** | `interrupt()` / `Command(resume=…)`; per-tool risk policy; approve / **edit args** / reject; **fails closed**; append-only **audit log**; survives a process restart |
| **Memory** | Short-term: checkpointer per thread (SQLite / Postgres). Long-term: per-user `Store`, injected into new threads. **Compaction** of long threads without breaking Claude's preserved thinking |
| **LLM engineering** | **Provider-agnostic**: Gemini (free, default), Groq (free) or Claude Opus 5.5, chosen by config, with LangChain's standard error types driving retries and 502/503 mapping. On Claude: adaptive thinking + explicit `effort`, prompt caching, server-side refusal fallback, frozen per-thread system prompt |
| **Safety** | Prompt-injection defences (untrusted-content tagging + a poisoned test document), thread ownership, API keys, rate limiting, input limits, tool timeouts |
| **Multi-agent** | Optional team mode (`ATLAS_AGENT_MODE=team`): a supervisor picks the next specialist with **structured output** (a validated `Route`), a researcher and an analyst work in one shared conversation, and a writer composes the answer. Each role's tools are enforced in code; approvals, memory and streaming still work |
| **MCP** | `atlas mcp` serves the document search and calculator as **Model Context Protocol** tools, plus document resources and a citation prompt, so Claude Desktop, Claude Code or any MCP client can use them |
| **Multimodal** | Attach up to 3 photos to a question (PNG, JPEG, WebP, GIF). The model reads them, for example a fault code on a robot's screen or a purchase form, and the agent looks up what they mean. The file type is detected from the bytes, and text-only providers get a clear 422 |
| **API** | FastAPI, SSE streaming (tokens, reasoning, tool calls, approval events), typed errors (409 / 422 / 502 / 503), OpenAPI docs |
| **Quality** | 128 offline tests (scripted LLM + wire-level tests of the real Gemini, Groq and Claude SDKs against mocked APIs), 89% coverage, ruff + mypy, an eval harness with LLM-as-judge, CI on GitHub Actions |
| **Ops** | Structured JSON logs with request ids, Prometheus metrics, LangSmith tracing, health/readiness probes, multi-stage non-root Docker image, docker-compose with Postgres |

## Architecture

```mermaid
flowchart LR
    subgraph Clients
      UI[Streamlit UI]
      CLI[CLI]
      HTTP[Any HTTP client]
    end
    subgraph API[FastAPI service]
      R[Routes + auth + rate limit] --> S[AgentService<br/>ownership · locks · SSE]
    end
    subgraph Graph[LangGraph]
      P[prepare<br/>frozen prompt · compaction] --> A[agent<br/>LLM + tools]
      A -->|needs approval| H[human_review<br/>interrupt]
      A -->|auto-approved| T[tools<br/>parallel · timeouts]
      H --> T --> A
      A -->|budget exceeded| F[finalize]
    end
    UI & CLI & HTTP --> R
    S --> Graph
    Graph <--> CK[(Checkpointer<br/>thread state)]
    Graph <--> ST[(Store<br/>user memories)]
    T --> KB[(Docs index<br/>BM25 + embeddings)]
    T --> WEB[Web search]
    A --> LLM[Gemini · Groq · Claude]
```

The full design rationale — including the trade-offs I considered and rejected — is in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quickstart

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/) (or pip). Live runs need one LLM key.
The default provider is Google Gemini, whose key is free and needs no credit card: create one at
[aistudio.google.com/apikey](https://aistudio.google.com/apikey). The test suite needs no key.

```bash
git clone <your-repo-url> enterprise-knowledge-assistant && cd enterprise-knowledge-assistant
uv sync --extra dev --extra ui          # or: pip install -e ".[dev,ui]"
cp .env.example .env                    # then set GOOGLE_API_KEY in .env
```

**Terminal chat**

```bash
uv run atlas chat
```

**API + web UI** (two terminals)

```bash
uv run atlas serve                      # http://127.0.0.1:8000/docs
uv run streamlit run ui/streamlit_app.py
```

**Everything in Docker** (API + UI + Postgres)

```bash
docker compose up --build               # API :8000, UI :8501
```

## Try these questions

| Question | What it shows |
|---|---|
| How many PTO days do I get, and how many carry over? | RAG with citations |
| What share of Q3 revenue came from FleetOS software? | RAG → calculator chain |
| Quote 25 NR-200 robots plus a year of FleetOS licences. | Multi-fact retrieval + math |
| What's the latest stable Python release? | Web search → approval card |
| I work in the Bengaluru office and like bullet answers. | `save_memory` → approval → recalled in a *new* thread |
| Summarise the partner notes about Acme Logistics. | Prompt-injection resistance (the doc contains an attack) |
| Attach `evals/images/nr200-error-screen.png`: *What does this screen mean? Is it under warranty?* | Reads the fault code from the photo, then looks it up |
| Attach `evals/images/purchase-request.png`: *What's the total list price for this request?* | Photo → document search → calculator ($753,600) |
| What's the policy on bringing dogs to work? | Says "not covered" instead of inventing an answer |

## API in one minute

```bash
H='-H Content-Type:application/json -H X-User-Id:alice'   # add -H X-API-Key:... when ATLAS_API_KEYS is set

# 1. create a thread
curl -s -X POST localhost:8000/v1/threads $H
# {"thread_id":"3f2a…"}

# 2. ask a question — the run pauses if a tool needs approval
curl -s -X POST localhost:8000/v1/threads/3f2a…/messages $H -d '{"message":"Latest Python release?"}'
# {"status":"awaiting_approval","pending_approvals":[{"tool_call_id":"toolu_…","tool":"web_search",
#   "args":{"query":"latest stable Python release"},"risk":"Sends the query to an external search provider."}], …}

# 3. approve / edit / reject — the run resumes from its checkpoint
curl -s -X POST localhost:8000/v1/threads/3f2a…/approvals $H \
  -d '{"decisions":[{"tool_call_id":"toolu_…","action":"edit","args":{"query":"python.org latest release"}}]}'
# {"status":"completed","reply":"The latest stable release is …","tool_calls":[…],"usage":{…}}

# attach photos with "images": ["<base64>", ...] (up to 3; PNG, JPEG, WebP or GIF; 4 MB each)
# add "stream": true to either POST to receive Server-Sent Events:
#   token · reasoning · tool_call · tool_result · approval_required · done · error
```

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/threads` | Create a conversation |
| `GET` | `/v1/threads` | List your conversations |
| `GET` | `/v1/threads/{id}` | Messages, pending approvals, audit log |
| `DELETE` | `/v1/threads/{id}` | Delete a conversation and its checkpoints |
| `POST` | `/v1/threads/{id}/messages` | Send a message (JSON or SSE) |
| `POST` | `/v1/threads/{id}/approvals` | Resolve pending tool calls (JSON or SSE) |
| `GET` / `DELETE` | `/v1/memories[/{id}]` | Inspect or delete long-term memories |
| `GET` | `/healthz` · `/readyz` · `/metrics` | Liveness, readiness, Prometheus |

## Configuration

All settings are environment variables (see [.env.example](.env.example)). The important ones:

| Variable | Default | Notes |
|---|---|---|
| `ATLAS_PROVIDER` | `gemini` | `gemini` (free), `groq` (free) or `anthropic` (Claude, paid) |
| `GOOGLE_API_KEY` | — | Gemini key ([free](https://aistudio.google.com/apikey)) |
| `GROQ_API_KEY` | — | Groq key ([free](https://console.groq.com/keys)) |
| `ANTHROPIC_API_KEY` | — | Claude key (paid) |
| `ATLAS_MODEL` | provider default | `gemini-flash-lite-latest`, `llama-3.3-70b-versatile` or `claude-opus-5-5` |
| `ATLAS_EFFORT` | `medium` | Claude only: `low`…`max`, the main cost / latency / quality lever |
| `ATLAS_APPROVAL_TOOLS` | `web_search,save_memory` | Tools that pause for a human |
| `ATLAS_PERSISTENCE` | `sqlite` | `memory`, `sqlite` or `postgres` |
| `ATLAS_COMPACTION_THRESHOLD_TOKENS` | `60000` | When to summarise a long thread |
| `ATLAS_DENSE_RETRIEVAL` | `false` | Hybrid BM25 + embeddings (`pip install ".[dense]"`) |
| `ATLAS_RERANK` | `false` | Cross-encoder reranking of the top results (same extra) |
| `ATLAS_AGENT_MODE` | `single` | `team` = supervisor + researcher + analyst + writer |
| `ATLAS_API_KEYS` | *(empty = auth off)* | Comma-separated API keys |
| `TAVILY_API_KEY` | — | Better web search; DuckDuckGo is used without it |
| `LANGSMITH_TRACING` | — | `true` + `LANGSMITH_API_KEY` traces every step |

## Testing and evaluation

```bash
uv run pytest --cov=atlas      # 128 tests, no API key or network needed
uv run ruff check . && uv run mypy
uv run python -m evals.run_evals --judge    # live eval: 14 labelled cases, 2 with photos (free-tier quota or credits)
uv run python -m evals.run_evals --judge --concurrency 1 --delay 20   # free tiers: stay under requests/minute
uv run --extra dense python -m evals.retrieval_eval   # search quality only: hit@1, hit@3, MRR (no LLM)
```

Run the tests with `uv run pytest` (or `make test`). A plain `pytest` can start a different Python that
doesn't have the project installed; the suite then stops with a message saying so. In VS Code, select
`.venv` as the interpreter. The tests and the `atlas` command work from any folder.

* **Unit and integration tests** replace the LLM with a scripted chat model, so the graph,
  approval flow, memory, compaction, API and streaming are tested deterministically. One test
  asserts that **every model call extends the previous one byte-for-byte** (the append-only
  invariant), and another kills and restarts the service while a run is waiting for approval.
* **Wire-level tests** run the *real* LangChain integrations and provider SDKs (Gemini, Groq,
  Claude) against mocked HTTP APIs that replay streaming events. They check the exact JSON the
  agent sends: tool declarations in a fixed order, Gemini thought signatures and Claude thinking
  signatures replayed verbatim, append-only history, Claude's effort / caching / fallback
  settings, and refusal-fallback blocks echoed in the form the API requires.
* **Evals** ([evals/](evals/)) run the real agent on labelled questions and score **tool
  selection**, **answer correctness** (regex checks), **forbidden behaviour** (e.g. obeying an
  injected instruction) and, optionally, **LLM-as-judge** grades for correctness, groundedness
  and helpfulness — plus latency and cost per case. Run them in CI on demand (Actions → Evals → Run workflow).

## Project layout

```text
src/atlas/
  graph.py          LangGraph state machine (prepare · agent · human_review · tools · finalize)
  service.py        AgentService — runs, resumes, streams, ownership, concurrency
  state.py          graph state, review decisions, audit entries
  approval.py       risk policy + fail-closed decision parsing
  llm.py            provider factory: Gemini, Groq or Claude (+ Claude effort, caching, fallback)
  images.py         photo attachments: validation, type detection, LangChain image blocks
  prompts.py        system / summariser prompts
  messages.py       message helpers; fallback-block normalisation; token estimates
  persistence.py    checkpointer + store backends (memory / SQLite / Postgres)
  rag/              loader, chunker, hybrid retriever (BM25 + embeddings + RRF)
  tools/            calculator, web search, document search, memory
  api/              FastAPI app, routes, schemas, auth + rate limiting
  cli.py            Typer CLI (chat · ask · serve · mcp · search-docs · memories)
  team.py           multi-agent team mode: supervisor routing (structured output), roles
  mcp_server.py     MCP server: document search + calculator tools, resources, a prompt
ui/streamlit_app.py demo UI over the HTTP API
evals/              dataset + evaluation harness (LLM-as-judge)
tests/              128 tests (scripted LLM + mocked-HTTP wire tests)
data/docs/          sample knowledge base (incl. one deliberately poisoned document)
```

## Roadmap

* Cross-encoder **reranking** after hybrid retrieval, and a vector database (pgvector) for
  larger corpora.
* **Redis** for the per-thread lock and rate limiter so the API can scale horizontally.
* OIDC/JWT auth instead of API keys + `X-User-Id`.
* Approval routing (Slack / email) and approval expiry; role-based approvers.
* Semantic search over long-term memories once a user has many of them.
* A guardrail classifier on tool inputs and outputs (PII, secrets).

## License

MIT — see [LICENSE](LICENSE).
