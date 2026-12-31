# Multi-agent customer support

A customer support assistant for BareONN, an Indian men's personal-care brand, built with FastAPI and LangGraph.
It answers product and policy questions from the company's PDFs, tracks orders, and handles cancellations,
delivery changes and returns under the written policies. Every order change or refund waits for a human to
approve it, and cases that need a person become escalation tickets.

## How it works

Each message first passes the input guardrails: a regex block list, plus a NeMo Guardrails check when
`ENABLE_NEMO=true`. It then runs through this LangGraph graph (`app/agents/graph.py`):

```mermaid
flowchart TD
    START([Customer message]) --> load_memory
    load_memory --> router
    router -->|product, policy, general| knowledge_agent
    router -->|order| order_agent
    router -->|returns| returns_agent
    router -->|escalation| escalation_agent
    router -->|out of scope| out_of_scope_agent
    order_agent -->|cancel or change allowed| approval
    returns_agent -->|eligible return| approval
    order_agent -->|lost parcel, address fix after dispatch| escalation_agent
    returns_agent -->|skin reaction, lost parcel| escalation_agent
    order_agent --> END([Reply])
    returns_agent --> END
    knowledge_agent --> END
    approval --> END
    escalation_agent --> END
    out_of_scope_agent --> END
```

| Node | What it does |
|---|---|
| `load_memory` | Loads the conversation's memory and its last 10 messages from Postgres. |
| `router` | Classifies the message: intent, order ID, requested action and return reason. |
| `knowledge_agent` | Answers product, policy and general questions from the PDF knowledge base in Pinecone, with sources. |
| `order_agent` | Tracks orders, cancels them, and changes the delivery address, pin code or phone number. |
| `returns_agent` | Handles returns and refunds. |
| `approval` | Pauses until a reviewer approves or rejects the change. |
| `escalation_agent` | Opens or updates a ticket with priority P1 to P3. A skin reaction gets a P1 safety ticket. |
| `out_of_scope_agent` | Declines questions unrelated to BareONN. |

Design notes:

- **Policy rules are code.** Plain Python functions in `app/domain/rules.py` decide whether an order can be
  cancelled or changed and whether a return is accepted. The LLM only extracts their inputs.
- **A human approves every change.** Cancellations, changes and refunds pause the graph with LangGraph's
  `interrupt`, and the policy is checked again before the order changes. Checkpoints are stored in Postgres,
  so a paused case survives a restart.
- **Customers see only their own orders.** A signed-in customer can ask "where is my order?" without an order
  ID. A guest can only check an order's status by its ID, and needs to sign in to cancel, change or return it.
- **Memory is per conversation.** The customer's profile (skin type, hair type, sensitivities), short notes and
  a summary of older messages are kept in Postgres, and updated in the background after the reply is sent.

## Tech stack

- FastAPI, with a plain HTML and JavaScript console
- LangGraph, with a Postgres checkpointer
- Postgres for customers, orders, messages, memory, tickets and trace events
- Pinecone with Gemini embeddings for the knowledge base
- Gemini, Groq or AWS Bedrock as the chat model
- NeMo Guardrails and Rius tracing, both optional

## Run locally

You need [uv](https://docs.astral.sh/uv/) (it installs Python 3.13 if needed), a Postgres database, and API
keys for Gemini and Pinecone.

1. Install the dependencies:

   ```bash
   uv sync
   ```

2. Create `.env` and fill in `DATABASE_URL`, `GEMINI_API_KEY`, `PINECONE_API_KEY` and `SESSION_SECRET`.
   [Configuration](#configuration) lists the other settings.

   ```bash
   cp .env.example .env
   uv run python -c "import secrets; print(secrets.token_urlsafe(32))"   # a value for SESSION_SECRET
   ```

3. Put the BareONN PDFs in `data/docs/policies/` and `data/docs/faq/` (they are not in the repo), then load
   them into Pinecone. The index is created if it doesn't exist.

   ```bash
   uv run python -m app.knowledge.ingest data/docs          # embeds new or changed files only
   uv run python -m app.knowledge.ingest data/docs --force  # re-embeds everything
   ```

4. Start the server and open http://127.0.0.1:8000:

   ```bash
   uv run uvicorn app.main:app --reload
   ```

On startup the app creates any missing tables and adds the demo customers and orders. It never drops or
overwrites data.

## Run with Docker

```bash
docker build -t multi-agent-support .
docker run --rm -p 8000:8000 --env-file .env multi-agent-support
```

The image reads its settings from environment variables, and `.env` is never copied into it. To load the
knowledge base from the container instead of from your machine, mount the PDFs:

```bash
docker run --rm --env-file .env -v "$PWD/data/docs:/app/data/docs:ro" multi-agent-support \
  python -m app.knowledge.ingest data/docs
```

## Configuration

Settings come from `.env` or the environment. The main ones:

| Variable | Purpose |
|---|---|
| `DATABASE_URL` | Postgres connection string. Required. |
| `GEMINI_API_KEY` | Required. Embeddings, memory updates and follow-up rewriting use Gemini whatever `LLM_PROVIDER` is. |
| `PINECONE_API_KEY` | Required. `PINECONE_INDEX` names the index (default `enterprise-multi-agent`). |
| `SESSION_SECRET` | Signs the sign-in cookie. Without it, every restart signs everyone out. |
| `LLM_PROVIDER` | Chat model: `gemini` (default), `groq` (needs `GROQ_API_KEY`) or `bedrock` (needs AWS credentials). |
| `ROUTER_PROVIDER` | `llm` (default, one structured LLM call), `decision` (Gemini Decisions API with LLM fallback) or `decision_only` (no LLM call). |
| `ENABLE_NEMO` | `true` (default) adds a NeMo Guardrails check, one extra LLM call (about 1 s) per message. |
| `SESSION_HTTPS_ONLY` | Set to `true` when the app is served over HTTPS. |
| `RIUS_API_KEY` | Turns on Rius tracing. Leave it empty if you don't use Rius. |

Model names and the other settings are in `app/config.py`.

## Try it

Startup seeds 11 demo customers and 14 orders from `data/customers.json` and `data/orders.json`, each order
set up for one scenario. Pick a customer in the **Signed in as** menu (a demo sign-in with no password),
approve or reject changes in the chat panel, and follow each step in the trace panel.

- "What is the return window?" (answered from the PDFs, with sources)
- As a guest: "Where is BO-100004?" (status only, no courier or tracking number)
- As Aarav Mehta: "Where is my order?", then "2" (picks BO-100014 from the list)
- As Aarav: "Cancel my order" (goes to approval)
- As Aarav: "I want to return BO-100007, it's still sealed" (approval), then the same for BO-100009 (window closed)
- As Priya Nair: "I opened the hair duo from BO-100008 and didn't like it" (First-Order Guarantee, capped at ₹349)
- "I got a rash after using the body lotion" (P1 safety ticket, also as a guest)
- "I'm Alex and I have sensitive skin", then "What do you know about me?" (memory)
- "What is the capital of France?" (out of scope)

Order dates are stored relative to the day they were seeded. Reset them before a demo:

```bash
uv run python scripts/reset_demo.py --yes   # DESTRUCTIVE: empties orders and approval requests in DATABASE_URL, then reseeds
```

## Tests

The tests replace the LLMs, Gemini and Pinecone with fakes, but need a real Postgres database, which they
empty between tests. Point `TEST_DATABASE_URL` at a database you can throw away. Without it the database
tests are skipped, and the suite refuses to run if it matches `DATABASE_URL`.

```bash
createdb bareonn_test   # or any empty database you can throw away
TEST_DATABASE_URL=postgresql://postgres@localhost:5432/bareonn_test uv run pytest
```

`scripts/check_router.py` sends about 40 labelled messages to the live router and prints PASS or FAIL for
each. Run it after changing the router prompt or model.

```bash
uv run python scripts/check_router.py                 # uses ROUTER_PROVIDER
uv run python scripts/check_router.py decision_only   # or llm, decision
```

## API

| Endpoint | Purpose |
|---|---|
| `POST /api/chat` | `{question, thread_id?}`. Returns the answer, or `approval_required` when a change needs review. |
| `POST /api/approve` | `{thread_id, approved}`. Approves or rejects the pending change. |
| `GET /api/session`, `POST /api/session` | Shows or sets the demo sign-in. `{customer_id: null}` signs out. |
| `GET /api/customers` | Demo customers for the sign-in menu. |
| `GET /api/events/{thread_id}` | Trace events for a conversation. |
| `GET /api/memory/{thread_id}` | What the bot remembers in a conversation. |
| `GET /api/escalations` | Latest tickets. |
| `GET /api/knowledge`, `/api/orders`, `/api/history/{thread_id}`, `/api/refund-requests/{thread_id}`, `/api/health` | Inspection. |

The demo sign-in, `/api/approve` and the inspection endpoints have no authentication, so use them only for
local development.

## Project layout

```text
app/
  main.py              FastAPI app and routes
  db.py                Postgres schema, seed data and queries
  agents/              LangGraph graph, router, prompts and one file per node
  domain/              Policy rules and order-tracking replies
  knowledge/ingest.py  PDF ingestion into Pinecone
  services/            LLM, embeddings, Pinecone, memory and guardrails
  static/, templates/  Console UI
data/                  Demo customers and orders; the PDFs go in data/docs/
rails/                 NeMo Guardrails config
scripts/               Demo reset and router check
tests/
```

## License

MIT. See [LICENSE](LICENSE).
