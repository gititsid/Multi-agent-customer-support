"""FastAPI API: real cloud services, durable conversation, thread-scoped Postgres memory."""
import uuid, logging, secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated
import rius
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.types import Command
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from starlette.middleware.sessions import SessionMiddleware
from app.config import settings
from app.db import (init, connect, event, documents, escalations, history, get_memory, customers, get_customer,
                    turn_context, is_new_thread, buffer_events, finish_turn, open_pool, close_pool, checkpoint_pool)
from app.services import vectorstore
from app.services.guardrails import validate
from app.services.memory import HISTORY_LIMIT, PROFILE_FIELDS, memory_job, normalise, update_memory
from app.agents.graph import build


def _session_secret():
    """SESSION_SECRET signs the sign-in cookie. Without it each process makes up its own secret, so a restart
    signs everyone out (and several workers would reject each other's cookies)."""
    if settings.session_secret:
        return settings.session_secret
    logging.getLogger(__name__).warning('SESSION_SECRET is not set: using a random secret, so sign-ins reset '
                                        'when the server restarts.')
    return secrets.token_urlsafe(32)


BASE = Path(__file__).parent
app = FastAPI(title='Enterprise Multi-Agent Support')
# Demo sign-in: a signed (readable but tamper-proof) cookie that holds only the customer's ID and name.
app.add_middleware(SessionMiddleware, secret_key=_session_secret(), session_cookie='bareonn_session',
                   max_age=7 * 24 * 3600, same_site='lax', https_only=settings.session_https_only)
app.mount('/static', StaticFiles(directory=BASE/'static'), name='static')
templates = Jinja2Templates(directory=BASE/'templates')
workflow = None
_checkpoint_pool = None
_stop_keep_warm = None



@app.on_event('startup')
def startup():
    global workflow, _checkpoint_pool, _stop_keep_warm
    if not settings.database_url: raise RuntimeError('DATABASE_URL is required')
    # Pay the ~2 s connection cost here, once, instead of on every request.
    open_pool()
    init()
    if settings.rius_api_key:
        rius.init(api_key=settings.rius_api_key, service_name=settings.rius_service_name,
                  capture_content=settings.rius_capture_content)
    _checkpoint_pool = checkpoint_pool()
    _checkpoint_pool.open(wait=True, timeout=30)
    checkpointer = PostgresSaver(_checkpoint_pool)
    checkpointer.setup()
    workflow = build(checkpointer)
    # Fail startup loudly if Pinecone is unreachable or the index has the wrong dimension.
    # Documents are loaded separately: uv run python -m app.knowledge.ingest data/docs
    vectorstore.index()
    # Keeps the search connection open between chats (see vectorstore.KEEP_WARM_SECONDS).
    _stop_keep_warm = vectorstore.keep_warm()



@app.on_event('shutdown')
def shutdown():
    global _checkpoint_pool, _stop_keep_warm
    if _stop_keep_warm is not None: _stop_keep_warm.set()
    _stop_keep_warm = None
    if _checkpoint_pool is not None: _checkpoint_pool.close()
    _checkpoint_pool = None
    close_pool()

class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    thread_id: str | None = None

class ApprovalRequest(BaseModel):
    thread_id: str
    approved: bool

class SessionRequest(BaseModel):
    customer_id: Annotated[str, Field(pattern=r'^CUST-\d{3}$')] | None = None  # None signs out (guest)

def run(thread_id, graph_input):
    """Run the graph and return (API response, graph output), without reading the checkpoint back.

    durability='exit' saves the checkpoint once when the run ends or pauses at an approval, instead of
    after every node. A crash mid-turn loses only that turn, which the client sees as an error anyway.
    """
    out = workflow.invoke(graph_input, config={'configurable': {'thread_id': thread_id}}, durability='exit')
    if out.get('__interrupt__'):
        return {'thread_id':thread_id,'status':'approval_required','approval':out['__interrupt__'][0].value}, out
    return {'thread_id':thread_id,'status':'completed','answer':out.get('answer') or 'No response available.'}, out

@app.get('/')
def home(request: Request): return templates.TemplateResponse(request, 'index.html', {})

BLOCKED_REPLY = 'I cannot help with that request.'


def _reply(result):
    return result['answer'] if result and result['status'] == 'completed' else None


def _signed_in(request):
    return {'customer_id': request.session.get('customer_id'), 'name': request.session.get('name')}


@app.get('/api/customers')
def customer_list():
    # Demo sign-in menu. Development-only, like the inspection endpoints: a real login replaces it.
    return [{'id': r['id'], 'name': r['name']} for r in customers()]


@app.get('/api/session')
def session_info(request: Request):
    return _signed_in(request)


@app.post('/api/session')
def sign_in(req: SessionRequest, request: Request):
    """Demo sign-in as a seeded customer, or sign out with customer_id null. An unknown ID changes nothing."""
    customer = get_customer(req.customer_id) if req.customer_id else None
    if req.customer_id and not customer:
        raise HTTPException(404, 'Unknown customer')
    request.session.clear()
    if customer:
        request.session.update(customer_id=customer['id'], name=customer['name'])
    return _signed_in(request)


WRONG_SIGN_IN = 'This conversation belongs to a different sign-in. Start a new case.'


@app.post('/api/chat')
@rius.observe
def chat(req: ChatRequest, request: Request, background_tasks: BackgroundTasks):
    customer = request.session.get('customer_id')  # from the signed cookie: no query
    thread = req.thread_id or str(uuid.uuid4())
    ctx = None
    if req.thread_id:
        # The memory loader's query, run here so a request for someone else's conversation is refused before
        # anything is written. load_memory reuses the result, so the owner check costs no extra query.
        ctx = turn_context(thread, history_limit=HISTORY_LIMIT)
        if not is_new_thread(ctx) and ctx['owner'] != customer:
            raise HTTPException(403, WRONG_SIGN_IN)
        old = workflow.get_state({'configurable': {'thread_id': thread}})
        if old.interrupts:
            raise HTTPException(409,'Resolve pending human approval before sending another message.')
    # Whoever starts a conversation owns it, including a brand-new thread_id the client chose. Guests own nothing.
    owner = customer if ctx is None or is_new_thread(ctx) else None
    started = datetime.now(timezone.utc)
    result, out, blocked = None, None, False
    # Node events are buffered and saved with both messages in one write when the turn ends,
    # including when it fails or pauses for approval (then there is no reply yet).
    with buffer_events() as buffered:
        try:
            try:
                validate(req.question)
            except ValueError as e:
                event(thread,'guardrail_blocked',{'reason':str(e)})
                result, blocked = {'thread_id':thread,'status':'completed','answer':BLOCKED_REPLY}, True
            else:
                result, out = run(thread, {'question':req.question,'thread_id':thread,'customer_id':customer,
                                           'customer_name':request.session.get('name'),
                                           'turn_context':ctx})
        except Exception as e:
            logging.getLogger(__name__).exception('Chat workflow failed')
            event(thread,'error',{'error_type':type(e).__name__,'message':str(e)[:300]})
        finally:
            # Saves the owner too, also when the turn paused for approval, was blocked or failed.
            finish_turn(thread, buffered, user_msg=req.question, user_at=started, assistant_msg=_reply(result),
                        owner=owner)
    if result is None:
        raise HTTPException(500,'Workflow failed; inspect server logs and /api/events/{thread_id}.')
    # Only turns where the router saw a new profile choice or another personal fact update memory. The update
    # runs after the response is sent, so it adds no latency to the reply.
    job = None if blocked else memory_job(out)
    if job:
        background_tasks.add_task(update_memory, thread, req.question, result.get('answer', ''), **job)
    return result


@app.post('/api/approve')
@rius.observe
def approve(req: ApprovalRequest):
    state = workflow.get_state({'configurable':{'thread_id':req.thread_id}})
    if not state.interrupts: raise HTTPException(409,'No pending approval for this case')
    result = None
    with buffer_events() as buffered:
        try:
            result, _ = run(req.thread_id, Command(resume={'approved':req.approved}))  # approvals never update memory
        except Exception as e:
            logging.getLogger(__name__).exception('Approval workflow failed')
            event(req.thread_id,'error',{'error_type':type(e).__name__,'message':str(e)[:300]})
        finally:
            finish_turn(req.thread_id, buffered, assistant_msg=_reply(result))
    if result is None:
        raise HTTPException(500,'Approval failed; inspect server logs.')
    return result


@app.get('/api/events/{thread_id}')
def events(thread_id: str):
    with connect() as c:
        rows=c.execute('SELECT kind,detail,created_at FROM events WHERE thread_id=%s ORDER BY created_at',(thread_id,)).fetchall()
    return [{'kind':r['kind'],'detail':r['detail'],'created_at':r['created_at'].isoformat()} for r in rows]

@app.get('/api/health')
def health():
    return {'ok':workflow is not None,'index':settings.pinecone_index,'knowledge_namespace':settings.kb_namespace}

@app.get('/api/knowledge')
def knowledge():
    return {'documents':[{'slug':d['slug'],'title':d['title'],'doc_code':d['doc_code'],'topic':d['topic'],
                          'chunks':d['chunk_count']} for d in documents()],
            'source':f'pinecone:{settings.kb_namespace}'}

@app.get('/api/orders')
def orders():
    # Local teaching dashboard only: protect this endpoint before internet deployment.
    with connect() as c:
        rows=c.execute('SELECT id,customer_id,product,status,amount,payment_mode,refunded,placed_at,courier,tracking_number,'
                       'expected_delivery_at FROM orders ORDER BY id').fetchall()
    return {'orders':[dict(r,amount=float(r['amount'])) for r in rows]}

@app.get('/api/escalations')
def escalation_tickets():
    # Support-console view of every conversation's tickets. Development-only: add authentication before deploying.
    return [{**{k: r[k] for k in ('ticket', 'thread_id', 'order_id', 'reason', 'priority', 'summary', 'status')},
             'created_at': r['created_at'].isoformat()} for r in escalations()]

@app.get('/api/history/{thread_id}')
def conversation_history(thread_id: str): return history(thread_id)

@app.get('/api/memory/{thread_id}')
def memory_info(thread_id: str):
    # Never expose this unauthenticated in public deployments.
    row = get_memory(thread_id)
    p = normalise(row)
    # A signed-in conversation has a row from its first message that only names its owner (updated_at NULL).
    updated = row['updated_at'] if row else None
    return {'thread_id':thread_id,'profile':{k:p[k] for k in PROFILE_FIELDS},'notes':p['notes'],
            'thread_summary':p['thread_summary'],'updated_at':updated.isoformat() if updated else None}

@app.get('/api/refund-requests/{thread_id}')
def refund_requests(thread_id: str):
    # Development-only: do not expose this endpoint without authentication.
    with connect() as c:
        rows=c.execute("SELECT id,order_id,decision,amount,created_at,decided_at FROM action_requests WHERE thread_id=%s AND action_type='refund' ORDER BY created_at DESC",(thread_id,)).fetchall()
    return [{'id':str(r['id']),'order_id':r['order_id'],'decision':r['decision'],'amount':float(r['amount']),'created_at':r['created_at'].isoformat(),'decided_at':r['decided_at'].isoformat() if r['decided_at'] else None} for r in rows]
