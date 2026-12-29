"""PostgreSQL is the transactional source of truth; schema changes and seed data are idempotent.

Connections come from an app-side pool, so a database call costs one network round trip instead of a
new TCP/TLS connection (about 2 s to the remote Render database). Connections are in autocommit
mode: a single statement needs no BEGIN/COMMIT round trips, and multi-statement work that must be
atomic uses `with c.transaction():`.
"""
import atexit, contextvars, json, threading, uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from psycopg import sql
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool
from app.config import settings
from app.domain.rules import (OPEN_STATUSES, cancellation_eligibility, modification_eligibility, normalise_new_value,
                              return_eligibility)


DATA=Path(__file__).resolve().parents[1]/'data'

# Columns added to the original orders table. ADD COLUMN IF NOT EXISTS keeps existing rows.
ORDER_COLUMNS = (
    'customer_phone TEXT', 'product TEXT', 'category TEXT', 'payment_mode TEXT', 'address TEXT',
    'pin_code TEXT', 'delivered_at TIMESTAMPTZ', 'final_sale BOOLEAN DEFAULT FALSE', 'alternate_phone TEXT',
    'customer_id TEXT REFERENCES customers(id)', 'placed_at TIMESTAMPTZ', 'courier TEXT', 'tracking_number TEXT',
    'expected_delivery_at TIMESTAMPTZ',
)
# Columns an approved modification may write (the names come from app.domain.rules, never from input).
MODIFIABLE_COLUMNS = {'address', 'pin_code', 'customer_phone', 'alternate_phone'}


_pool = None
_pool_url = None
_pool_lock = threading.Lock()


def _new_pool(url, min_size, max_size, **kwargs):
    # No per-checkout health check: it would cost a round trip on every query. TCP keepalives stop
    # idle connections being dropped, and max_lifetime recycles them regularly.
    return ConnectionPool(url, min_size=min_size, max_size=max_size, open=False, max_idle=300, max_lifetime=1800,
                          kwargs={'autocommit': True, 'row_factory': dict_row,
                                  'keepalives': 1, 'keepalives_idle': 30, **kwargs})


def pool():
    """The shared pool for DATABASE_URL, created on first use (and again if the URL changes)."""
    global _pool, _pool_url
    if not settings.database_url: raise RuntimeError('DATABASE_URL is required')
    with _pool_lock:
        if _pool is None or _pool_url != settings.database_url:
            if _pool is not None: _pool.close()
            _pool, _pool_url = _new_pool(settings.database_url, 2, 10), settings.database_url
            _pool.open(wait=False)
        return _pool


def open_pool(min_size=2, timeout=30):
    """Open the pool and wait until min_size connections are ready (call at startup)."""
    global _pool, _pool_url
    if not settings.database_url: raise RuntimeError('DATABASE_URL is required')
    with _pool_lock:
        if _pool is not None: _pool.close()
        _pool, _pool_url = _new_pool(settings.database_url, min_size, max(min_size, 10)), settings.database_url
        _pool.open(wait=True, timeout=timeout)
    return _pool


def close_pool():
    global _pool, _pool_url
    with _pool_lock:
        if _pool is not None: _pool.close()
        _pool, _pool_url = None, None


atexit.register(close_pool)


def checkpoint_pool(min_size=1, max_size=5):
    """A separate pool for LangGraph's PostgresSaver, which needs prepare_threshold=0 (statements are
    prepared on first use). The app pool can't use that setting because migrate() sends several
    statements in one call. The caller opens and closes it."""
    if not settings.database_url: raise RuntimeError('DATABASE_URL is required')
    return _new_pool(settings.database_url, min_size, max_size, prepare_threshold=0)


def connect():
    """Borrow a pooled connection: `with connect() as c: ...` returns it to the pool afterwards."""
    return pool().connection()


_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS customers(id TEXT PRIMARY KEY,name TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS orders(id TEXT PRIMARY KEY,customer TEXT,status TEXT,amount NUMERIC(12,2),delivered BOOLEAN DEFAULT FALSE,refunded BOOLEAN DEFAULT FALSE);
{''.join(f'ALTER TABLE orders ADD COLUMN IF NOT EXISTS {column};' for column in ORDER_COLUMNS)}
CREATE INDEX IF NOT EXISTS orders_customer_recent ON orders(customer_id,placed_at DESC);
CREATE TABLE IF NOT EXISTS events(id UUID PRIMARY KEY,thread_id TEXT,kind TEXT,detail JSONB,created_at TIMESTAMPTZ DEFAULT now());
CREATE INDEX IF NOT EXISTS events_thread ON events(thread_id,created_at);
CREATE TABLE IF NOT EXISTS messages(id UUID PRIMARY KEY,thread_id TEXT,role TEXT,content TEXT,created_at TIMESTAMPTZ DEFAULT now());
CREATE INDEX IF NOT EXISTS messages_thread ON messages(thread_id,created_at);
CREATE TABLE IF NOT EXISTS documents(slug TEXT PRIMARY KEY,title TEXT NOT NULL,doc_code TEXT,doc_type TEXT,topic TEXT,
  version TEXT,effective_date TEXT,file_hash TEXT NOT NULL,chunk_count INT NOT NULL,ingested_at TIMESTAMPTZ DEFAULT now());
CREATE SEQUENCE IF NOT EXISTS escalation_ticket_seq START 10001;
CREATE TABLE IF NOT EXISTS escalations(id UUID PRIMARY KEY,ticket TEXT UNIQUE NOT NULL DEFAULT 'TKT-' || nextval('escalation_ticket_seq'),
  thread_id TEXT NOT NULL,order_id TEXT,reason TEXT NOT NULL,priority TEXT NOT NULL,summary TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'open',created_at TIMESTAMPTZ DEFAULT now(),updated_at TIMESTAMPTZ DEFAULT now());
CREATE UNIQUE INDEX IF NOT EXISTS escalations_one_open ON escalations(thread_id,reason) WHERE status='open';
CREATE TABLE IF NOT EXISTS action_requests(id UUID PRIMARY KEY,thread_id TEXT NOT NULL,order_id TEXT NOT NULL,
  action_type TEXT NOT NULL,payload JSONB NOT NULL DEFAULT '{{}}',amount NUMERIC(12,2) NOT NULL DEFAULT 0,
  decision TEXT NOT NULL DEFAULT 'pending',created_at TIMESTAMPTZ DEFAULT now(),decided_at TIMESTAMPTZ);
CREATE UNIQUE INDEX IF NOT EXISTS action_requests_one_pending ON action_requests(thread_id,order_id,action_type) WHERE decision='pending';
CREATE TABLE IF NOT EXISTS thread_memory(thread_id TEXT PRIMARY KEY,customer_id TEXT,name TEXT,skin_type TEXT,hair_type TEXT,
  sensitivities JSONB NOT NULL DEFAULT '[]',contact_preference TEXT,notes JSONB NOT NULL DEFAULT '[]',
  thread_summary TEXT,summary_upto TIMESTAMPTZ,updated_at TIMESTAMPTZ DEFAULT now());
"""
# The older refund_requests, memory_facts, memories and knowledge_documents tables are no longer used.
# They are not created any more, but existing ones are left untouched.
# thread_memory.customer_id is the conversation's owner: the signed-in customer who started it (finish_turn
# writes it, /api/chat checks it through turn_context). It is NULL for guest conversations.


def migrate():
    """Create missing tables, columns and indexes in one round trip. Never drops or rewrites existing data."""
    with connect() as c:
        with c.transaction():
            c.execute(_SCHEMA)


_SEED_COLUMNS = ('id', 'customer_id', 'customer', 'customer_phone', 'product', 'category', 'amount', 'payment_mode',
                 'status', 'address', 'pin_code', 'delivered', 'delivered_at', 'refunded', 'final_sale', 'placed_at',
                 'courier', 'tracking_number', 'expected_delivery_at')
# What seeding fills on an order that already exists: only these columns, and only where they are NULL, so an
# order keeps its status, address, phone and refund. placed_at keeps its seeded distance from the order's own
# delivered_at, so an order seeded weeks ago is never placed after it was delivered.
_BACKFILL = {
    'customer_id': 'COALESCE(orders.customer_id,EXCLUDED.customer_id)',
    'placed_at': 'COALESCE(orders.placed_at,orders.delivered_at-(EXCLUDED.delivered_at-EXCLUDED.placed_at),EXCLUDED.placed_at)',
    'courier': 'COALESCE(orders.courier,EXCLUDED.courier)',
    'tracking_number': 'COALESCE(orders.tracking_number,EXCLUDED.tracking_number)',
    'expected_delivery_at': 'COALESCE(orders.expected_delivery_at,EXCLUDED.expected_delivery_at)',
}
# The WHERE skips rows with nothing to fill, so seeding again rewrites no row.
_SEED_ORDERS = (
    f"INSERT INTO orders({','.join(_SEED_COLUMNS)}) VALUES({','.join(f'%({k})s' for k in _SEED_COLUMNS)}) "
    f"ON CONFLICT (id) DO UPDATE SET {','.join(f'{k}={v}' for k, v in _BACKFILL.items())} "
    f"WHERE ({','.join(f'orders.{k}' for k in _BACKFILL)}) IS DISTINCT FROM ({','.join(_BACKFILL.values())})")


def seed_orders(c):
    """Insert missing demo customers and orders, and fill the tracking columns that existing orders lack.
    Day counts in orders.json become timestamps relative to now. Idempotent: see _BACKFILL."""
    now = datetime.now(timezone.utc)

    def ago(days):
        return None if days is None else now - timedelta(days=days)

    def ahead(days):
        return None if days is None else now + timedelta(days=days)

    customers = [(x['id'], x['name']) for x in json.loads((DATA/'customers.json').read_text())]
    rows = []
    for o in json.loads((DATA/'orders.json').read_text()):
        delivered_at = ago(o['delivered_days_ago'])
        rows.append({**{k: o[k] for k in _SEED_COLUMNS if k in o}, 'delivered': delivered_at is not None,
                     'delivered_at': delivered_at, 'placed_at': ago(o['placed_days_ago']),
                     'expected_delivery_at': ahead(o['expected_delivery_in_days'])})
    with c.cursor() as cur:
        # Customers first: orders.customer_id references them.
        cur.executemany('INSERT INTO customers(id,name) VALUES(%s,%s) ON CONFLICT (id) DO NOTHING', customers)
        cur.executemany(_SEED_ORDERS, rows)


def init():
    migrate()
    with connect() as c:
        with c.transaction():
            seed_orders(c)


# Trace events raised while a chat turn runs are collected here and saved with finish_turn(), so a
# turn makes one write instead of one per node. Outside a turn (e.g. the background memory task)
# event() writes immediately.
_turn_events = contextvars.ContextVar('turn_events', default=None)


@contextmanager
def buffer_events():
    buffered = []
    token = _turn_events.set(buffered)
    try:
        yield buffered
    finally:
        _turn_events.reset(token)


def event(thread,kind,detail):
    buffered = _turn_events.get()
    if buffered is not None:
        buffered.append((thread, kind, json.dumps(detail, default=str), datetime.now(timezone.utc)))
        return
    with connect() as c:c.execute('INSERT INTO events(id,thread_id,kind,detail) VALUES(%s,%s,%s,%s::jsonb)',(uuid.uuid4(),thread,kind,json.dumps(detail,default=str)))


def finish_turn(thread, events, user_msg=None, user_at=None, assistant_msg=None, owner=None):
    """Save a turn's user message, assistant reply and buffered events in one statement.
    Explicit timestamps keep the user message before the events and the reply after them.

    owner is the signed-in customer starting the thread. The same statement records them as its owner
    (thread_memory.customer_id) whether or not there is a reply yet, so a first message that pauses for
    approval, is blocked or fails still belongs to them. An existing thread_memory row is never changed."""
    now = datetime.now(timezone.utc)
    messages = []
    if user_msg is not None:
        messages.append(('user', user_msg, user_at or now))
    if assistant_msg is not None:
        # Strictly after the user message and every event, so ordering never depends on the random ids.
        latest = max([now, *(m[2] for m in messages), *(e[3] for e in events)])
        messages.append(('assistant', assistant_msg, latest + timedelta(microseconds=1)))
    if not messages and not events and not owner:
        return
    # updated_at stays NULL: the row holds no memory yet (save_memory sets it and never touches customer_id).
    owner_insert = ('o AS (INSERT INTO thread_memory(thread_id,customer_id,updated_at) VALUES(%(t)s,%(owner)s,NULL) '
                    'ON CONFLICT (thread_id) DO NOTHING RETURNING 1), ') if owner else ''
    with connect() as c:
        c.execute(
            'WITH ' + owner_insert + 'm AS (INSERT INTO messages(id,thread_id,role,content,created_at) '
            '  SELECT id,%(t)s,role,content,ts FROM unnest(%(mid)s::uuid[],%(mrole)s::text[],%(mtext)s::text[],%(mts)s::timestamptz[]) '
            '  AS x(id,role,content,ts) RETURNING 1), '
            'e AS (INSERT INTO events(id,thread_id,kind,detail,created_at) '
            '  SELECT id,thread_id,kind,detail::jsonb,ts FROM unnest(%(eid)s::uuid[],%(ethread)s::text[],%(ekind)s::text[],'
            '  %(edetail)s::text[],%(ets)s::timestamptz[]) AS y(id,thread_id,kind,detail,ts) RETURNING 1) '
            'SELECT (SELECT count(*) FROM m) AS messages,(SELECT count(*) FROM e) AS events',
            {'t': thread, 'owner': owner,
             'mid': [uuid.uuid4() for _ in messages], 'mrole': [m[0] for m in messages],
             'mtext': [m[1] for m in messages], 'mts': [m[2] for m in messages],
             'eid': [uuid.uuid4() for _ in events], 'ethread': [e[0] for e in events], 'ekind': [e[1] for e in events],
             'edetail': [e[2] for e in events], 'ets': [e[3] for e in events]})


def message(thread,role,content):
    with connect() as c:c.execute('INSERT INTO messages(id,thread_id,role,content) VALUES(%s,%s,%s,%s)',(uuid.uuid4(),thread,role,content))


def history(thread,limit=12):
    with connect() as c:return list(reversed(c.execute('SELECT role,content FROM messages WHERE thread_id=%s ORDER BY created_at DESC,id DESC LIMIT %s',(thread,limit)).fetchall()))


_MEMORY_JSON = ("(SELECT row_to_json(r) FROM (SELECT name,skin_type,hair_type,sensitivities,contact_preference,notes,thread_summary "
                "FROM thread_memory WHERE thread_id=%(t)s) r)")
# Messages after this are not in thread_summary yet.
_SUMMARY_UPTO = "coalesce((SELECT summary_upto FROM thread_memory WHERE thread_id=%(t)s),'-infinity'::timestamptz)"


def turn_context(thread_id, history_limit=10):
    """Everything a turn needs from Postgres in one round trip: the thread's memory row (or None), its last
    history_limit messages (oldest first), how many of its messages are not in the summary yet, and its owner
    (thread_memory.customer_id: the signed-in customer who started it, or None)."""
    with connect() as c:
        row = c.execute(
            f"SELECT {_MEMORY_JSON} AS memory,"
            "       (SELECT customer_id FROM thread_memory WHERE thread_id=%(t)s) AS owner,"
            "       (SELECT coalesce(json_agg(json_build_object('role',h.role,'content',h.content) ORDER BY h.created_at,h.id),'[]') "
            "        FROM (SELECT id,role,content,created_at FROM messages WHERE thread_id=%(t)s "
            "              ORDER BY created_at DESC,id DESC LIMIT %(hl)s) h) AS history,"
            f"       (SELECT count(*) FROM messages WHERE thread_id=%(t)s AND created_at>{_SUMMARY_UPTO}) AS unsummarised",
            {'t': thread_id, 'hl': history_limit}).fetchone()
    return {'memory': row['memory'], 'history': row['history'], 'unsummarised': row['unsummarised'],
            'owner': row['owner']}


def is_new_thread(ctx):
    """True if turn_context found nothing for the thread: no thread_memory row and no messages, so whoever sends
    the first message starts it. Without a row, summary_upto falls back to -infinity, so unsummarised then counts
    every message of the thread."""
    return ctx['memory'] is None and ctx['unsummarised'] == 0


def memory_for_update(thread_id, keep=10):
    """A thread's memory row (or None) and its summary backlog, in one round trip.

    The backlog is the messages not in thread_summary yet, except the newest `keep`, oldest first, as
    {role, content, created_at}. created_at is ISO text that Postgres reads back exactly, so the last one can
    be saved as summary_upto."""
    with connect() as c:
        row = c.execute(
            f"SELECT {_MEMORY_JSON} AS memory,"
            "       (SELECT coalesce(json_agg(json_build_object('role',b.role,'content',b.content,'created_at',b.created_at) "
            "                                 ORDER BY b.created_at,b.id),'[]') "
            "        FROM (SELECT id,role,content,created_at FROM messages "
            f"              WHERE thread_id=%(t)s AND created_at>{_SUMMARY_UPTO} "
            "              ORDER BY created_at DESC,id DESC OFFSET %(keep)s) b) AS backlog",
            {'t': thread_id, 'keep': keep}).fetchone()
    return row['memory'], row['backlog']


def get_document(slug):
    with connect() as c:return c.execute('SELECT * FROM documents WHERE slug=%s',(slug,)).fetchone()


def upsert_document(d):
    with connect() as c:
        c.execute('INSERT INTO documents(slug,title,doc_code,doc_type,topic,version,effective_date,file_hash,chunk_count) '
                  'VALUES(%(slug)s,%(title)s,%(doc_code)s,%(doc_type)s,%(topic)s,%(version)s,%(effective_date)s,%(file_hash)s,%(chunk_count)s) '
                  'ON CONFLICT(slug) DO UPDATE SET title=EXCLUDED.title,doc_code=EXCLUDED.doc_code,doc_type=EXCLUDED.doc_type,'
                  'topic=EXCLUDED.topic,version=EXCLUDED.version,effective_date=EXCLUDED.effective_date,'
                  'file_hash=EXCLUDED.file_hash,chunk_count=EXCLUDED.chunk_count,ingested_at=now()', d)


def documents():
    with connect() as c:
        return c.execute('SELECT slug,title,doc_code,doc_type,topic,version,effective_date,chunk_count,ingested_at '
                         'FROM documents ORDER BY doc_type,title').fetchall()


def customers():
    """The demo customers, for the console's sign-in menu."""
    with connect() as c:return c.execute('SELECT id,name FROM customers ORDER BY id').fetchall()


def get_customer(customer_id):
    with connect() as c:return c.execute('SELECT id,name FROM customers WHERE id=%s',(customer_id,)).fetchone()


def _order(row):
    if row: row['amount']=float(row['amount'])
    return row


def get_order(order_id, customer_id=None):
    """The order, or None. With customer_id, only if that customer owns it, so another customer's order looks
    exactly like a wrong ID."""
    with connect() as c:
        if not customer_id:
            return _order(c.execute('SELECT * FROM orders WHERE id=%s',(order_id,)).fetchone())
        return _order(c.execute('SELECT * FROM orders WHERE id=%s AND customer_id=%s',(order_id,customer_id)).fetchone())


def customer_orders(customer_id, limit=5):
    """A customer's recent orders in one query: those still in progress first, then the rest, newest first."""
    with connect() as c:
        rows = c.execute('SELECT * FROM orders WHERE customer_id=%s '
                         'ORDER BY coalesce(status = ANY(%s), FALSE) DESC, placed_at DESC NULLS LAST, id DESC LIMIT %s',
                         (customer_id, list(OPEN_STATUSES), limit)).fetchall()
    return [_order(r) for r in rows]


def _is_first_order(c, order):
    if not order.get('customer_phone') or not order.get('delivered_at'): return False
    earlier=c.execute('SELECT 1 FROM orders WHERE customer_phone=%s AND id<>%s AND delivered AND delivered_at<%s LIMIT 1',
                      (order['customer_phone'],order['id'],order['delivered_at'])).fetchone()
    return earlier is None


def is_first_order(order):
    """True if no other order with the same phone number was delivered earlier (POL-RET-02 §4)."""
    with connect() as c:return _is_first_order(c, order)


# Columns save_memory may write (thread_id and customer_id never come from a caller's keys).
MEMORY_COLUMNS = ('name', 'skin_type', 'hair_type', 'sensitivities', 'contact_preference', 'notes',
                  'thread_summary', 'summary_upto')
_JSONB_MEMORY_COLUMNS = {'sensitivities', 'notes'}


def get_memory(thread_id):
    """A thread's memory row, or None if nothing has been saved yet."""
    with connect() as c:return c.execute('SELECT * FROM thread_memory WHERE thread_id=%s',(thread_id,)).fetchone()


def save_memory(thread_id, changes, add_sensitivity=None):
    """Create or update a thread's memory row in one statement and return it (None if there was nothing to save).

    Only the keys in `changes` are written; None clears a column (an empty list for the JSONB lists).
    add_sensitivity appends one value to sensitivities unless it is already there, atomically.
    """
    unknown = set(changes) - set(MEMORY_COLUMNS)
    if unknown:
        raise ValueError(f'Unknown memory columns: {sorted(unknown)}')
    if add_sensitivity is not None and 'sensitivities' in changes:
        raise ValueError('Pass sensitivities or add_sensitivity, not both')
    if not changes and add_sensitivity is None:
        return None
    columns = [k for k in MEMORY_COLUMNS if k in changes]
    params = [Jsonb(changes[k] or []) if k in _JSONB_MEMORY_COLUMNS else changes[k] for k in columns]
    names = [sql.Identifier(k) for k in columns]
    values = [sql.Placeholder()] * len(columns)
    updates = [sql.SQL('{0}=EXCLUDED.{0}').format(sql.Identifier(k)) for k in columns]
    if add_sensitivity is not None:
        names.append(sql.Identifier('sensitivities'))
        values.append(sql.SQL('jsonb_build_array(%s::text)'))
        updates.append(sql.SQL('sensitivities=CASE WHEN thread_memory.sensitivities @> EXCLUDED.sensitivities '
                               'THEN thread_memory.sensitivities ELSE thread_memory.sensitivities || EXCLUDED.sensitivities END'))
        params.append(add_sensitivity)
    query = sql.SQL('INSERT INTO thread_memory(thread_id,{names}) VALUES(%s,{values}) '
                    'ON CONFLICT (thread_id) DO UPDATE SET {updates},updated_at=now() RETURNING *').format(
        names=sql.SQL(',').join(names), values=sql.SQL(',').join(values), updates=sql.SQL(',').join(updates))
    with connect() as c:
        return c.execute(query, [thread_id, *params]).fetchone()


def record_action_request(thread_id, order_id, action_type, amount, payload):
    """Store a request that needs human approval. Idempotent: one pending request per thread, order and action,
    which matters because LangGraph re-runs the approval node from the top when it resumes."""
    with connect() as c:
        row=c.execute('INSERT INTO action_requests(id,thread_id,order_id,action_type,amount,payload) VALUES(%s,%s,%s,%s,%s,%s::jsonb) '
                      "ON CONFLICT (thread_id,order_id,action_type) WHERE decision='pending' "
                      'DO UPDATE SET amount=EXCLUDED.amount,payload=EXCLUDED.payload RETURNING id',
                      (uuid.uuid4(),thread_id,order_id,action_type,amount,json.dumps(payload,default=str))).fetchone()
    return str(row['id'])


def decide_action_request(request_id, approved):
    """Record the reviewer's decision and apply it in one transaction. Request and order rows are locked, and
    the policy is checked again against the current order, so a request is never applied twice."""
    with connect() as c, c.transaction():
        req=c.execute('SELECT * FROM action_requests WHERE id=%s FOR UPDATE',(request_id,)).fetchone()
        if not req: raise ValueError('Unknown action request')
        if req['decision']!='pending': return {'decision': req['decision'], 'message': None}
        order=_order(c.execute('SELECT * FROM orders WHERE id=%s FOR UPDATE',(req['order_id'],)).fetchone())
        if not order: raise ValueError('Order not found')
        decision, message = _APPLY[req['action_type']](c, req, order) if approved else ('rejected', None)
        c.execute('UPDATE action_requests SET decision=%s,decided_at=now() WHERE id=%s',(decision,request_id))
        return {'decision': decision, 'message': message}


def _apply_refund(c, req, order):
    p=req['payload']
    # Time windows count from when the customer asked, not from when the reviewer decided.
    check=return_eligibility(order, p.get('reason'), p.get('opened'), req['created_at'], _is_first_order(c, order))
    if check.status!='eligible' or check.code!=p.get('resolution'):
        return ('already_refunded' if check.code=='already_refunded' else 'no_longer_eligible'), check.message
    c.execute("UPDATE orders SET refunded=TRUE,status='Refund approved' WHERE id=%s",(order['id'],))
    return 'approved', None


def _apply_cancel(c, req, order):
    # Cancellation depends on the live warehouse status, so check it again now.
    check=cancellation_eligibility(order)
    if check.status!='eligible':
        return 'no_longer_eligible', check.message
    c.execute("UPDATE orders SET status='Cancelled',refunded=%s WHERE id=%s",(order.get('payment_mode')!='COD',order['id']))
    return 'approved', None


def _apply_modify(c, req, order):
    p=req['payload']
    check=modification_eligibility(order, p.get('change'))
    if (check.status!='eligible' or check.field!=p.get('field') or check.field not in MODIFIABLE_COLUMNS
            or normalise_new_value(p.get('change'), p.get('value'))!=p.get('value')):
        return 'no_longer_eligible', check.message
    c.execute(sql.SQL('UPDATE orders SET {}=%s WHERE id=%s').format(sql.Identifier(check.field)),(p['value'],order['id']))
    return 'approved', None


_APPLY = {'refund': _apply_refund, 'cancel': _apply_cancel, 'modify': _apply_modify}


def create_escalation(thread_id, order_id, reason, priority, summary):
    """Open a ticket, or append to the open ticket for the same conversation and reason."""
    new_id = uuid.uuid4()
    with connect() as c:
        row = c.execute(
            'INSERT INTO escalations(id,thread_id,order_id,reason,priority,summary) VALUES(%s,%s,%s,%s,%s,%s) '
            "ON CONFLICT (thread_id,reason) WHERE status='open' DO UPDATE SET "
            "summary=CASE WHEN position(EXCLUDED.summary IN escalations.summary)>0 THEN escalations.summary "
            "ELSE escalations.summary || E'\\n' || EXCLUDED.summary END,"
            'order_id=COALESCE(escalations.order_id,EXCLUDED.order_id),updated_at=now() '
            'RETURNING id,ticket', (new_id,thread_id,order_id,reason,priority,summary[:1000])).fetchone()
    return {'ticket': row['ticket'], 'created': row['id'] == new_id}


def escalations(limit=50):
    with connect() as c:
        return c.execute('SELECT ticket,thread_id,order_id,reason,priority,summary,status,created_at,updated_at '
                         'FROM escalations ORDER BY created_at DESC LIMIT %s', (limit,)).fetchall()