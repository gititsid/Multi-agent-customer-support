# Multi-agent customer support

A FastAPI + LangGraph support assistant for customer support of an Indian men's personal-care brand. It answers
product and policy questions from the company PDFs, handles returns, cancellations and address or phone
changes under the written policies, sends every order action to a human for approval, opens escalation
tickets, and remembers what the customer said earlier in the conversation.

## How a message is handled

```mermaid
flowchart TD
    START --> load_memory
    load_memory --> router
    router -->|product / policy / general| knowledge_agent
    router -->|order| order_agent
    router -->|returns| returns_agent
    router -->|escalation| escalation_agent
    router -->|out_of_scope| out_of_scope_agent
    out_of_scope_agent --> END
    order_agent -->|cancel / change allowed| approval
    order_agent -->|address fix after dispatch| escalation_agent
    returns_agent -->|eligible| approval
    returns_agent -->|skin reaction / lost parcel| escalation_agent
    order_agent --> END
    returns_agent --> END
    approval --> END
    knowledge_agent --> END
    escalation_agent --> END
```

| Step | What it does |
|---|---|
| `load_memory` | Loads this thread's memories: all of them from Postgres when there are 15 or fewer, otherwise a Pinecone search with the question. |
| `router` | One structured LLM call picks the intent and extracts the order ID, topic, action, return reason and new address or phone. An order ID is only accepted if someone actually wrote it, and it carries over to later turns. |
| `knowledge_agent` | Searches the PDF knowledge base (filtered by topic) and answers with citations. Product answers follow the no-medical-advice rules. |
| `order_agent` | Order status, cancellation and delivery-detail changes, decided by the POL-CAN-03 rules. |
| `returns_agent` | Returns and refunds, decided by the POL-RET-02 rules (7-day sealed returns, 48-hour damage claims, the First-Order Guarantee, Final Sale items and so on). |
| `approval` | Pauses the graph with `interrupt` until a reviewer approves or rejects. The policy is checked again before the order changes. |
| `escalation_agent` | Opens or updates a ticket (`TKT-10001`, priority P1 to P3 per POL-ESC-06). Skin reactions get the mandatory safety reply. |
| `out_of_scope_agent` | Fixed polite reply, with no answer-LLM call, for questions unrelated to BareONN. |

After the reply is sent, a background task asks the LLM which facts to add, update or delete in the
thread's memory (`app/services/memory.py`).

### What the bot answers

It answers questions about (products, orders, deliveries, returns, policies, the company), about
what the customer said earlier in the conversation, greetings, and short general skin, hair and body-care
tips with no medical advice. The router sends everything else, such as "What is an LLM?" or "What is the
capital of France?", to `out_of_scope`. The general prompt also declines unrelated questions, in case the
router gets one wrong.

### Database round trips

The Render database is far away: opening a connection takes about 2 s and each query about 0.3–0.5 s.

- `app/db.py` keeps an app-side connection pool (`psycopg_pool`) in autocommit mode, so a query costs one
  round trip and no reconnect. LangGraph's checkpointer has its own small pool.
- `load_memory` loads the thread's memories and recent messages in one query.
- Trace events are buffered during a turn and saved, with the user message and reply, in one statement.
- The graph runs with `durability='exit'`, so the checkpoint is written once per turn (or when it pauses
  for approval) instead of after every node.

Render's own connection pooling (PgBouncer) doesn't help here: it runs next to the database, so the app
would still pay the long network round trips for every new connection.

Eligibility decisions live in `app/domain/rules.py` as plain functions; the LLM only extracts their inputs.

## Setup

```bash
uv sync
```

`.env` needs at least `DATABASE_URL`, `GROQ_API_KEY` (or `LLM_PROVIDER=bedrock` with AWS credentials),
`GEMINI_API_KEY` and `PINECONE_API_KEY`. Optional settings are in `app/config.py`, including
`PINECONE_INDEX`, `KB_NAMESPACE` (default `kb-v1`), `MEMORY_NAMESPACE` (default `thread-memory`) and
`ENABLE_NEMO`.

## Load the knowledge base

Put the PDFs under `data/docs/` (`data/docs/policies/`, `data/docs/faq/`), then run:

```bash
uv run python -m app.knowledge.ingest data/docs          # only new or changed files are embedded
uv run python -m app.knowledge.ingest data/docs --force  # re-embed everything
```

Each PDF is converted to Markdown with `pymupdf4llm` (no OCR), page footers are removed, and the text is
split on `##` / `###` headings without ever splitting a table. Chunks are stored as `{slug}#0000`,
`{slug}#0001`, ... with the title, section and topic as metadata. Renaming or deleting a PDF leaves its
old chunks in Pinecone; delete those by hand.

## Run

```bash
uv run uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000. Startup creates missing tables and columns and seeds any missing demo
orders. It never drops data.

## Demo orders

`data/orders.json` has 13 orders, each set up for one scenario (see its `scenario` field). Delivery dates
are stored relative to the day they were seeded, so reset them before a demo:

```bash
uv run python scripts/reset_demo.py --yes   # DESTRUCTIVE: empties orders and approval requests in DATABASE_URL
```

Things to try:

- "What is the return window?" or "Is the face wash okay for oily skin?"
- "I want to return BO-100007, it's still sealed" (approval), and the same for BO-100009 (window closed)
- "I opened the hair duo from BO-100008 and didn't like it" (First-Order Guarantee, capped at ₹349)
- "Cancel BO-100001" (approval) and "Cancel BO-100004" (in transit: refuse at the doorstep)
- "Change the phone on BO-100001 to 9820011223", or fix the address on BO-100004 (courier ticket)
- "I got a rash after using the body lotion" (P1 safety ticket)
- "I'm Alex and I have sensitive skin", then later "what do you know about me?"

## Check the live router

```bash
uv run python scripts/check_router.py   # about 17 LLM calls
```

It sends labelled messages (off-topic, grooming, BareONN, policy, product, order, return, escalation and
memory questions) to the real router and prints PASS or FAIL for each. Run it after changing
`prompts.ROUTER` or the model.

## NeMo guardrails

With `ENABLE_NEMO=true` (the default), every message makes one extra LLM call before the graph runs. The
regex block list in `app/services/guardrails.py` always runs. Set `ENABLE_NEMO=false` in `.env` to trade
that check for about one second per message.

## Tests

The tests fake the LLM, Gemini and Pinecone, and use a real Postgres that they empty between tests.
Point `TEST_DATABASE_URL` at a disposable database; tests that need it are skipped when it is unset, and
the suite refuses to run if it matches `DATABASE_URL`.

```bash
createdb bareonn_test   # or any empty database you can throw away
TEST_DATABASE_URL=postgresql://postgres@localhost:5432/bareonn_test uv run pytest
```

## API

| Endpoint | Purpose |
|---|---|
| `POST /api/chat` | `{question, thread_id?}`. Returns `completed` with an answer, or `approval_required` with the request. |
| `POST /api/approve` | `{thread_id, approved}` resumes a paused conversation. |
| `GET /api/events/{thread_id}` | Every node's trace events. |
| `GET /api/memory/{thread_id}` | The thread's memories. |
| `GET /api/escalations` | Latest tickets. |
| `GET /api/knowledge`, `/api/orders`, `/api/refund-requests/{thread_id}`, `/api/history/{thread_id}`, `/api/health` | Inspection. |

The inspection endpoints have no authentication and are for local development only.
