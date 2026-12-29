# Multi-agent customer support

A FastAPI + LangGraph support assistant for customer support of an Indian men's personal-care brand. It answers
product and policy questions from the company PDFs, handles returns, cancellations and address or phone
changes under the written policies, sends every order action to a human for approval, opens escalation
tickets, and remembers what the customer said earlier in the conversation. A signed-in customer can ask
"where is my order?" without knowing the order ID.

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
| `router` | One classification call picks the intent, topic, action and return reason (see [Router providers](#router-providers)). The same call reads profile facts for [memory](#memory) and, when there are earlier messages, whether the message is a follow-up such as "how much is it?" (`needs_rewrite`). An order ID is only accepted if someone actually wrote it. A later order or return request without an order ID reuses it only when the router judges the message is about that order (see [Which order a message is about](#which-order-a-message-is-about)). |
| `knowledge_agent` | Searches the whole PDF knowledge base in one query (the topic is not a filter, since a product's price sits in the Company Profile) and answers with citations, using the customer's profile and summary. A follow-up is first rewritten into a standalone search query by `REWRITE_MODEL`, using the last 6 messages; the answer prompt still gets the original message. Product and policy answers also see the last 6 messages, general replies the last 10. Product answers follow the no-medical-advice rules. |
| `order_agent` | Order tracking, the customer's list of recent orders ("do I have any delivered orders?"), cancellation and delivery-detail changes, decided by the POL-CAN-03 rules. A signed-in customer only reaches their own orders, and a request without an order ID uses their recent orders; a guest can only check a status by order ID (see [Sign-in and order lookup](#sign-in-and-order-lookup)). Tracking replies are templates, with no LLM call. |
| `returns_agent` | Returns and refunds, decided by the POL-RET-02 rules (7-day sealed returns, 48-hour damage claims, the First-Order Guarantee, Final Sale items and so on). Needs a sign-in, except for skin reactions, which always go to the safety specialist. "Return my order" without an order ID uses the customer's recent deliveries. |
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

Memory stays per thread, also for signed-in customers. `thread_memory.customer_id` records the conversation's
owner: the signed-in customer who started it (see [Sign-in and order lookup](#sign-in-and-order-lookup)). A
signed-in conversation gets that row with its first message, so the row can hold an owner and no memory yet.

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

### Sign-in and order lookup

The console's **Signed in as** menu is a demo sign-in. `POST /api/session` checks that the customer exists and
stores their ID and name in a signed session cookie (`bareonn_session`, Starlette's `SessionMiddleware`). The
cookie can be read but not changed, and the customer's identity never comes from the chat text.

| Request | Guest | Signed in |
|---|---|---|
| "Where is BO-100004?" | Status, stage line and delivery date | Also the product, courier and tracking number, for their own orders only |
| "Where is my order?" | Asked for the order ID | Their orders in progress, found with one query |
| "Do I have any delivered orders?" | Asked to sign in | Their 5 most recent orders with each status |
| Cancel or change an order | Asked to sign in | Their own orders, if the status allows it |
| Return an order | Asked to sign in; a skin reaction still gets the safety reply and a P1 ticket | Their own orders; without an ID, their recent deliveries |

- **Ownership check.** With a sign-in, every order lookup also filters by `orders.customer_id`. Another
  customer's order gets the same "I could not find order … on your account" reply as a wrong ID.
- **Read-only guests.** Order IDs are sequential and easy to guess, so a guest can only check a status, and
  never sees the product, courier or tracking number. Escalations stay open to everyone.
- **Orders without an ID.** The agents load the customer's 5 newest orders, those in progress first, and keep
  the ones the request fits:
  - a status question: the orders in progress, or the newest order when none is;
  - a question about their orders in general (order action `list`): all of them, with each status;
  - a cancellation: the orders `cancellation_eligibility` allows;
  - a change: the orders `modification_eligibility` allows, including an address fix after dispatch, which
    becomes a courier ticket;
  - a return (`returns_agent`): orders delivered in the last 14 days that aren't refunded. 14 days is the
    longest window in POL-RET-02.

  One match is answered as if the customer had named it. Several are listed with numbers, and the customer
  replies with the number or the order ID. A new phone number or address, or a return's reason and seal status,
  given with the request is kept. When nothing matches, the reply for the newest order that is still in
  progress (for a return, the newest delivered order) explains why. A list number such as "2" is read before
  classification, so it makes no router call (the trace shows "via list number").
- **Order ID spellings.** "BO-100004", "bo 100004", "BO100004", "B0-100004" (a zero for the O) and dashes
  other than the plain hyphen all read as BO-100004, in the router, in pin-code and phone extraction and in
  memory notes. In an order or return request, text written like an order ID with the wrong number of digits
  ("BO-10007") gets "please check the order ID" instead of an answer about another order.
- **One owner per conversation.** The first message of a signed-in conversation saves
  `thread_memory.customer_id`, in the same statement as the messages, also when that message pauses for
  approval, is blocked or fails. A `thread_id` with no `thread_memory` row and no messages is new, so whoever
  sends it starts the conversation. Any other `thread_id` must belong to the signed-in customer (guest
  conversations have no owner), or `/api/chat` answers 403 before writing anything. The console starts a new
  case whenever the menu changes.
- **The name.** Replies get the name on the account from the sign-in cookie ("Signed-in customer: Aarav
  Mehta" in the reply prompt), with no query. Memory stays per conversation.

`/api/approve` is the reviewer's action, so it has no owner check. Escalation tickets have no ownership check
either: a ticket records the order the conversation is about, which can be an ID the customer typed. The
First-Order Guarantee still recognises a customer by phone number.

### Which order a message is about

The router decides this for every message:

1. A list number ("2") picks the listed order.
2. An order ID in the message wins. With the LLM router, the LLM's pick is used when the message has several.
3. In an order or return request, text written like an order ID with the wrong number of digits means no order:
   the agent asks the customer to check the ID. A new address, phone number or pin code the bot asked for is
   never read this way.
4. A reply to the bot's own question keeps the order the bot asked about.
5. Another order or return request reuses the order from earlier in the conversation only if the router says the
   message is about that order ("has it shipped?", "cancel it"), and only while that order is in the 6 recent
   messages the router reads. "Do I have any delivered orders?", "my other order", or a new request that doesn't
   point at it get no order: the account lookup for a signed-in customer, a request for the order ID for a guest.
6. Product, policy, general and escalation messages, including disputes, keep the remembered order, so tickets
   still record it.

For step 5 the Decisions API gets one yes/no question (`same_order`) in its existing call, asked only while an
earlier order is in those 6 messages. The LLM router answers the same question as a field, and its input names the
order ("Order discussed earlier: BO-100014."). The trace shows the answer as "about earlier order".

### Database round trips

The Render database is far away: opening a connection takes about 2 s and each query about 0.3–0.5 s.

- `app/db.py` keeps an app-side connection pool (`psycopg_pool`) in autocommit mode, so a query costs one
  round trip and no reconnect. LangGraph's checkpointer has its own small pool.
- `load_memory` loads the thread's memory row and recent messages in one query. On a follow-up message,
  `/api/chat` runs that query itself to check the conversation's owner, and `load_memory` reuses the result,
  so the owner check adds no query. The signed-in customer comes from the cookie, with no query.
- A signed-in request without an order ID, including "do I have any delivered orders?" and "return my order",
  adds one query (`customer_orders`), the same as a lookup by ID.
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

Also set `SESSION_SECRET`, which signs the sign-in cookie (`itsdangerous`, installed by `uv sync`, does the
signing). Without it the app makes up a random secret at startup, so every restart signs everyone out.
Generate one with `python -c "import secrets; print(secrets.token_urlsafe(32))"`. Set
`SESSION_HTTPS_ONLY=true` when the app is served over HTTPS.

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

Open http://127.0.0.1:8000. Startup creates missing tables and columns, seeds any missing demo customers and
orders, and fills the owner, order date, courier and expected delivery date of existing orders that lack them.
It never drops data or changes any other value, and running it again rewrites nothing.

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

`data/orders.json` has 14 orders for the 11 customers in `data/customers.json`, each set up for one scenario
(see its `scenario` field). Aarav Mehta has four: BO-100001 (placed), BO-100014 (in transit), and BO-100007 and
BO-100009 (delivered). Order, delivery and expected-delivery dates are stored relative to the day they were
seeded, so reset them before a demo:

```bash
uv run python scripts/reset_demo.py --yes   # DESTRUCTIVE: empties orders and approval requests in DATABASE_URL
```

Things to try. Cancelling, changing or returning an order needs a sign-in as its owner.

- "What is the return window?" or "Is the face wash okay for oily skin?"
- As a guest: "Where is BO-100004?" (status only), then "Cancel BO-100001" (asks you to sign in)
- As Meera Joshi: "Where is my order?" (full tracking for BO-100004)
- As Aarav Mehta: "Where is my order?", then "2" (picks BO-100014 with no router call; see the trace), then
  "has it shipped?" (still BO-100014), then "Do I have any delivered orders?" (his 4 recent orders)
- As Aarav: "do you know my name" (the name from the sign-in)
- As Aarav: "Cancel my order" (straight to approval: BO-100001 is his only order that can still be cancelled),
  and "Where is BO-100004?" (not on his account)
- As Aarav: "return my order" (asks why for BO-100007, his only order delivered in the last 14 days)
- As Rohan Iyer: "where is B0-100007" (with a zero: not on his account), then "where is BO-10007" (asks him to
  check the ID)
- As Aarav: "Change my phone number to 9820011223", then "1"
- As Aarav: "I want to return BO-100007, it's still sealed" (approval), and the same for BO-100009 (window closed)
- As Priya Nair: "I opened the hair duo from BO-100008 and didn't like it" (First-Order Guarantee, capped at ₹349)
- As Meera: "Cancel my order" (in transit: refuse at the doorstep), or fix the address on BO-100004 (courier ticket)
- As Ishita Banerjee: "Cancel my order" (lost in transit: logistics ticket)
- As Aarav: "I want to change my phone number", then "1", then "98200 11223" (the bot asks for each detail)
- "I got a rash after using the body lotion" (P1 safety ticket, also as a guest)
- "I'm Alex and I have sensitive skin", then later "what do you know about me?" (`/api/memory/{thread_id}`
  shows what was saved)
- "I have oily skin, which face wash should I use?" (saved with no extra LLM call; see the trace)

## Check the live router

```bash
uv run python scripts/check_router.py                 # ROUTER_PROVIDER from .env, about 40 calls
uv run python scripts/check_router.py decision_only   # or llm / decision
```

It sends labelled messages (off-topic, grooming, BareONN, policy, product, order, return, escalation and
memory questions, order requests without an order ID, profile facts for memory, replies to the order
agent's follow-up questions, and messages after an order was discussed, checking whether each is about that
order) to the real router and prints PASS or FAIL for each. Run it after changing `prompts.ROUTER`, the router questions or the model.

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
| `POST /api/chat` | `{question, thread_id?}`, as the customer in the sign-in cookie. Returns `completed` with an answer, or `approval_required` with the request. 403 if the conversation belongs to another sign-in, 409 while it waits for approval. |
| `POST /api/approve` | `{thread_id, approved}` resumes a paused conversation. |
| `GET /api/customers` | The demo customers, for the sign-in menu. |
| `GET /api/session`, `POST /api/session` | Who is signed in. `{customer_id}` signs in as a demo customer, `{customer_id: null}` signs out. |
| `GET /api/events/{thread_id}` | Every node's trace events. |
| `GET /api/memory/{thread_id}` | The thread's profile, notes and summary. |
| `GET /api/escalations` | Latest tickets. |
| `GET /api/knowledge`, `/api/orders`, `/api/refund-requests/{thread_id}`, `/api/history/{thread_id}`, `/api/health` | Inspection. |

The inspection endpoints, `/api/approve` and the demo sign-in (anyone can pick any customer) have no
authentication and are for local development only. A real login, such as a phone number and a one-time code,
can replace the sign-in menu without changing the ownership checks.
