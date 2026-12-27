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
| `load_memory` | Loads this thread's memory row (profile, notes, summary) and its last 10 messages from Postgres in one query. |
| `router` | One classification call picks the intent, topic, action and return reason (see [Router providers](#router-providers)). The same call reads profile facts for [memory](#memory) and, when there are earlier messages, whether the message is a follow-up such as "how much is it?" (`needs_rewrite`). An order ID is only accepted if someone actually wrote it, and it carries over to later turns. |
| `knowledge_agent` | Searches the whole PDF knowledge base in one query (the topic is not a filter, since a product's price sits in the Company Profile) and answers with citations, using the customer's profile and summary. A follow-up is first rewritten into a standalone search query by `REWRITE_MODEL`, using the last 6 messages; the answer prompt still gets the original message. Product and policy answers also see the last 6 messages, general replies the last 10. Product answers follow the no-medical-advice rules. |
| `order_agent` | Order status, cancellation and delivery-detail changes, decided by the POL-CAN-03 rules. |
| `returns_agent` | Returns and refunds, decided by the POL-RET-02 rules (7-day sealed returns, 48-hour damage claims, the First-Order Guarantee, Final Sale items and so on). |
| `approval` | Pauses the graph with `interrupt` until a reviewer approves or rejects. The policy is checked again before the order changes. |
| `escalation_agent` | Opens or updates a ticket (`TKT-10001`, priority P1 to P3 per POL-ESC-06). Skin reactions get the mandatory safety reply. |
| `out_of_scope_agent` | Fixed polite reply, with no answer-LLM call, for questions unrelated to BareONN. |

After the reply is sent, a background task updates the thread's memory when the turn needs it (see [Memory](#memory)).

### Memory

Memory is kept per conversation (`thread_id`) in one Postgres row, `thread_memory`. Pinecone holds only the
knowledge base.

| Part | Filled by |
|---|---|
| `skin_type`, `hair_type`, `sensitivities`, `contact_preference` | The router, in its existing call. Values come from fixed lists. With the Decisions API, a value is saved only at confidence `MEMORY_MIN_CONFIDENCE` (0.7) or higher. |
| `name` and up to 12 `notes` (an allergy, an ongoing issue, a travel or delivery constraint, a callback time) | The memory model, only when the router's yes/no personal-fact question says the message states such a fact. |
| `thread_summary` | The memory model, for messages older than the last 10. |

`load_memory` reads the row with the recent messages. The knowledge agent puts the profile and the summary
into product, policy and general prompts. After the reply, `app/services/memory.py` updates the row:

- Most turns (order IDs, greetings, policy questions) make no memory call and no write.
- A new profile choice, such as "I have oily skin", is one database write with no LLM call.
- A personal fact, such as "I'm Sid" or "I'm allergic to menthol", makes one call to `MEMORY_MODEL`. That
  model is always Gemini, whatever `LLM_PROVIDER` is. The same call folds any waiting old messages into the
  summary.
- In long chats, one call updates the summary once 8 messages are waiting outside the 10-message window,
  about every 4 turns.

Notes never keep order IDs, phone numbers or email addresses, and trace events name the fields that changed
but never their values. If `LLM_PROVIDER=gemini` uses the same model as `MEMORY_MODEL`, memory calls share
its quota.

Memory is per thread because the app doesn't verify who the customer is. `thread_memory.customer_id` is
reserved for a future verified login and nothing uses it yet.

### What the bot answers

It answers questions about (products, orders, deliveries, returns, policies, the company), about
what the customer said earlier in the conversation, greetings, and short general skin, hair and body-care
tips with no medical advice. The router sends everything else, such as "What is an LLM?" or "What is the
capital of France?", to `out_of_scope`. The general prompt also declines unrelated questions, in case the
router gets one wrong.

### Router providers

`ROUTER_PROVIDER` in `.env` picks how the router classifies each message:

| Value | How it classifies |
|---|---|
| `llm` (default) | One structured LLM call, which also extracts the new address, pin code or phone number. |
| `decision` | The Gemini Decisions API (`DECISION_MODEL`). It falls back to the LLM when intent confidence is below `DECISION_MIN_CONFIDENCE` (0.6), for one-message order changes, and on API errors. |
| `decision_only` | The Decisions API alone, with no LLM call. The top choice is accepted at any confidence, and an API error routes the message to `general`. Phone numbers and pin codes are found with a regex; an address is always asked for in a follow-up message. |

Customers usually ask for a change first ("I want to change my phone number") and give the details when
asked. When `order_agent` asks for an order ID or a new value, it saves what it is waiting for in
`state['awaiting']`. On the next turn, the router also decides whether the message answers that question
(an extra yes/no question in the same Decisions call, or `answers_last_question` for the LLM). If it does,
the pending request continues with the message as the detail, and `order_agent` validates it as usual. If
the customer asks about something else, the message is routed normally and `awaiting` is cleared.

### Database round trips

The Render database is far away: opening a connection takes about 2 s and each query about 0.3–0.5 s.

- `app/db.py` keeps an app-side connection pool (`psycopg_pool`) in autocommit mode, so a query costs one
  round trip and no reconnect. LangGraph's checkpointer has its own small pool.
- `load_memory` loads the thread's memory row and recent messages in one query.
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
`PINECONE_INDEX`, `KB_NAMESPACE` (default `kb-v1`), `MEMORY_MODEL` (default `gemini-3.5-flash-lite`),
`REWRITE_MODEL` (default `gemini-3.5-flash-lite`, always Gemini), `MEMORY_MIN_CONFIDENCE` (default 0.7) and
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

## Removing old memory data

Earlier versions also stored memories in the Pinecone namespace `thread-memory` and the Postgres table
`memories`. Nothing reads them now, and the app never deletes them. To clean up by hand:

1. In the Pinecone console, open your `PINECONE_INDEX` (`enterprise-multi-agent` by default). Check that
   the vectors in the `thread-memory` namespace have `thread_id` metadata and no `doc_slug`.
2. Delete only the `thread-memory` namespace. Never delete the index or the `kb-v1` namespace: they hold
   the knowledge base.
3. Remove `MEMORY_NAMESPACE` from `.env` if it is there.
4. Optionally, drop the unused table with `DROP TABLE memories;`.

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
- "I want to change my phone number", then "BO-100001", then "98200 11223" (the bot asks for each detail)
- "I got a rash after using the body lotion" (P1 safety ticket)
- "I'm Alex and I have sensitive skin", then later "what do you know about me?" (`/api/memory/{thread_id}`
  shows what was saved)
- "I have oily skin, which face wash should I use?" (saved with no extra LLM call; see the trace)

## Check the live router

```bash
uv run python scripts/check_router.py                 # ROUTER_PROVIDER from .env, about 27 calls
uv run python scripts/check_router.py decision_only   # or llm / decision
```

It sends labelled messages (off-topic, grooming, BareONN, policy, product, order, return, escalation and
memory questions, profile facts for memory, plus replies to the order agent's follow-up questions) to the
real router and prints PASS or FAIL for each. Run it after changing `prompts.ROUTER`, the router questions or the model.

## NeMo guardrails

With `ENABLE_NEMO=true` (the default), every message makes one extra LLM call before the graph runs. The
regex block list in `app/services/guardrails.py` always runs. Set `ENABLE_NEMO=false` in `.env` to trade
that check for about one second per message.

## Tests

The tests fake the chat, memory and rewrite LLMs, Gemini and Pinecone, and use a real Postgres that they empty between tests.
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
| `GET /api/memory/{thread_id}` | The thread's profile, notes and summary. |
| `GET /api/escalations` | Latest tickets. |
| `GET /api/knowledge`, `/api/orders`, `/api/refund-requests/{thread_id}`, `/api/history/{thread_id}`, `/api/health` | Inspection. |

The inspection endpoints have no authentication and are for local development only.
