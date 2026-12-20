"""PostgreSQL is the transactional source of truth; schema changes and seed data are idempotent."""
import json, uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from app.config import settings
from app.domain.rules import cancellation_eligibility, modification_eligibility, normalise_new_value, return_eligibility


DATA=Path(__file__).resolve().parents[1]/'data'

# Columns added to the original orders table. ADD COLUMN IF NOT EXISTS keeps existing rows.
ORDER_COLUMNS = (
    'customer_phone TEXT', 'product TEXT', 'category TEXT', 'payment_mode TEXT', 'address TEXT',
    'pin_code TEXT', 'delivered_at TIMESTAMPTZ', 'final_sale BOOLEAN DEFAULT FALSE', 'alternate_phone TEXT',
)
# Columns an approved modification may write (the names come from app.domain.rules, never from input).
MODIFIABLE_COLUMNS = {'address', 'pin_code', 'customer_phone', 'alternate_phone'}


def connect():
    if not settings.database_url: raise RuntimeError('DATABASE_URL is required')
    return psycopg.connect(settings.database_url,row_factory=dict_row)


def migrate():
    """Create missing tables and columns. Never drops or rewrites existing data."""
    with connect() as c:
        c.execute('CREATE TABLE IF NOT EXISTS orders(id TEXT PRIMARY KEY,customer TEXT,status TEXT,amount NUMERIC(12,2),delivered BOOLEAN DEFAULT FALSE,refunded BOOLEAN DEFAULT FALSE)')
        for column in ORDER_COLUMNS:
            c.execute(f'ALTER TABLE orders ADD COLUMN IF NOT EXISTS {column}')
        c.execute('CREATE TABLE IF NOT EXISTS events(id UUID PRIMARY KEY,thread_id TEXT,kind TEXT,detail JSONB,created_at TIMESTAMPTZ DEFAULT now())')
        c.execute('CREATE TABLE IF NOT EXISTS messages(id UUID PRIMARY KEY,thread_id TEXT,role TEXT,content TEXT,created_at TIMESTAMPTZ DEFAULT now())')
        # The older refund_requests, memory_facts and knowledge_documents tables are no longer used.
        # They are not created any more, but existing ones are left untouched.
        c.execute('CREATE TABLE IF NOT EXISTS documents(slug TEXT PRIMARY KEY,title TEXT NOT NULL,doc_code TEXT,doc_type TEXT,topic TEXT,'
                  'version TEXT,effective_date TEXT,file_hash TEXT NOT NULL,chunk_count INT NOT NULL,ingested_at TIMESTAMPTZ DEFAULT now())')
        c.execute('CREATE SEQUENCE IF NOT EXISTS escalation_ticket_seq START 10001')
        c.execute("CREATE TABLE IF NOT EXISTS escalations(id UUID PRIMARY KEY,ticket TEXT UNIQUE NOT NULL DEFAULT 'TKT-' || nextval('escalation_ticket_seq'),"
                  "thread_id TEXT NOT NULL,order_id TEXT,reason TEXT NOT NULL,priority TEXT NOT NULL,summary TEXT NOT NULL,"
                  "status TEXT NOT NULL DEFAULT 'open',created_at TIMESTAMPTZ DEFAULT now(),updated_at TIMESTAMPTZ DEFAULT now())")
        # At most one open ticket per conversation and reason; follow-ups are appended to it.
        c.execute("CREATE UNIQUE INDEX IF NOT EXISTS escalations_one_open ON escalations(thread_id,reason) WHERE status='open'")
        c.execute('CREATE TABLE IF NOT EXISTS action_requests(id UUID PRIMARY KEY,thread_id TEXT NOT NULL,order_id TEXT NOT NULL,'
                  "action_type TEXT NOT NULL,payload JSONB NOT NULL DEFAULT '{}',amount NUMERIC(12,2) NOT NULL DEFAULT 0,"
                  "decision TEXT NOT NULL DEFAULT 'pending',created_at TIMESTAMPTZ DEFAULT now(),decided_at TIMESTAMPTZ)")
        c.execute("CREATE UNIQUE INDEX IF NOT EXISTS action_requests_one_pending ON action_requests(thread_id,order_id,action_type) "
                  "WHERE decision='pending'")
        c.execute('CREATE TABLE IF NOT EXISTS memories(id UUID PRIMARY KEY,thread_id TEXT NOT NULL,content TEXT NOT NULL,'
                  'created_at TIMESTAMPTZ DEFAULT now(),updated_at TIMESTAMPTZ DEFAULT now())')
        c.execute('CREATE INDEX IF NOT EXISTS memories_thread ON memories(thread_id)')


def seed_orders(c):
    """Insert demo orders that are missing. delivered_days_ago becomes a timestamp relative to now."""
    now = datetime.now(timezone.utc)
    for o in json.loads((DATA/'orders.json').read_text()):
        days = o['delivered_days_ago']
        delivered_at = None if days is None else now - timedelta(days=days)
        c.execute('INSERT INTO orders(id,customer,customer_phone,product,category,amount,payment_mode,status,address,pin_code,'
                  'delivered,delivered_at,refunded,final_sale) VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) '
                  'ON CONFLICT (id) DO NOTHING',
                  (o['id'],o['customer'],o['customer_phone'],o['product'],o['category'],o['amount'],o['payment_mode'],
                   o['status'],o['address'],o['pin_code'],delivered_at is not None,delivered_at,o['refunded'],o['final_sale']))


def init():
    migrate()
    with connect() as c:
        seed_orders(c)


def event(thread,kind,detail):
    with connect() as c:c.execute('INSERT INTO events(id,thread_id,kind,detail) VALUES(%s,%s,%s,%s::jsonb)',(uuid.uuid4(),thread,kind,json.dumps(detail,default=str)))


def message(thread,role,content):
    with connect() as c:c.execute('INSERT INTO messages(id,thread_id,role,content) VALUES(%s,%s,%s,%s)',(uuid.uuid4(),thread,role,content))


def history(thread,limit=12):
    with connect() as c:return list(reversed(c.execute('SELECT role,content FROM messages WHERE thread_id=%s ORDER BY created_at DESC,id DESC LIMIT %s',(thread,limit)).fetchall()))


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


def _order(row):
    if row: row['amount']=float(row['amount'])
    return row


def get_order(order_id):
    with connect() as c:return _order(c.execute('SELECT * FROM orders WHERE id=%s',(order_id,)).fetchone())


def _is_first_order(c, order):
    if not order.get('customer_phone') or not order.get('delivered_at'): return False
    earlier=c.execute('SELECT 1 FROM orders WHERE customer_phone=%s AND id<>%s AND delivered AND delivered_at<%s LIMIT 1',
                      (order['customer_phone'],order['id'],order['delivered_at'])).fetchone()
    return earlier is None


def is_first_order(order):
    """True if no other order with the same phone number was delivered earlier (POL-RET-02 §4)."""
    with connect() as c:return _is_first_order(c, order)


def memories(thread_id, limit=None):
    """A thread's long-term memories, oldest first."""
    with connect() as c:
        return c.execute('SELECT id::text AS id,content,updated_at FROM memories WHERE thread_id=%s ORDER BY created_at,id LIMIT %s',
                         (thread_id,limit)).fetchall()


def add_memory(thread_id, content):
    memory_id=uuid.uuid4()
    with connect() as c:c.execute('INSERT INTO memories(id,thread_id,content) VALUES(%s,%s,%s)',(memory_id,thread_id,content))
    return str(memory_id)


def update_memory(memory_id, thread_id, content):
    with connect() as c:
        c.execute('UPDATE memories SET content=%s,updated_at=now() WHERE id=%s AND thread_id=%s',(content,memory_id,thread_id))


def delete_memory(memory_id, thread_id):
    with connect() as c:c.execute('DELETE FROM memories WHERE id=%s AND thread_id=%s',(memory_id,thread_id))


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
    with connect() as c:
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