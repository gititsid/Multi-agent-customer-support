"""FastAPI API: real cloud services, durable conversation, thread-scoped Postgres memory."""
import uuid, logging
from datetime import datetime, timezone
from pathlib import Path
import rius
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.types import Command
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from app.config import settings
from app.db import (init, connect, event, documents, escalations, history, get_memory,
                    buffer_events, finish_turn, open_pool, close_pool, checkpoint_pool)
from app.services import vectorstore
from app.services.guardrails import validate
from app.services.memory import PROFILE_FIELDS, memory_job, normalise, update_memory
from app.agents.graph import build


BASE = Path(__file__).parent
app = FastAPI(title='Enterprise Multi-Agent Support')
app.mount('/static', StaticFiles(directory=BASE/'static'), name='static')
templates = Jinja2Templates(directory=BASE/'templates')
workflow = None
_checkpoint_pool = None



@app.on_event('startup')
def startup():
    global workflow, _checkpoint_pool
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



@app.on_event('shutdown')
def shutdown():
    global _checkpoint_pool
    if _checkpoint_pool is not None: _checkpoint_pool.close()
    _checkpoint_pool = None
    close_pool()

class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    thread_id: str | None = None

class ApprovalRequest(BaseModel):
    thread_id: str
    approved: bool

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


@app.post('/api/chat')
@rius.observe
def chat(req: ChatRequest, background_tasks: BackgroundTasks):
    thread = req.thread_id or str(uuid.uuid4())
    if req.thread_id:
        old = workflow.get_state({'configurable': {'thread_id': thread}})
        if old.interrupts:
            raise HTTPException(409,'Resolve pending human approval before sending another message.')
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
                result, out = run(thread, {'question':req.question,'thread_id':thread})
        except Exception as e:
            logging.getLogger(__name__).exception('Chat workflow failed')
            event(thread,'error',{'error_type':type(e).__name__,'message':str(e)[:300]})
        finally:
            finish_turn(thread, buffered, user_msg=req.question, user_at=started, assistant_msg=_reply(result))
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
        rows=c.execute('SELECT id,product,status,amount,payment_mode,refunded FROM orders ORDER BY id').fetchall()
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
    return {'thread_id':thread_id,'profile':{k:p[k] for k in PROFILE_FIELDS},'notes':p['notes'],
            'thread_summary':p['thread_summary'],'updated_at':row['updated_at'].isoformat() if row else None}

@app.get('/api/refund-requests/{thread_id}')
def refund_requests(thread_id: str):
    # Development-only: do not expose this endpoint without authentication.
    with connect() as c:
        rows=c.execute("SELECT id,order_id,decision,amount,created_at,decided_at FROM action_requests WHERE thread_id=%s AND action_type='refund' ORDER BY created_at DESC",(thread_id,)).fetchall()
    return [{'id':str(r['id']),'order_id':r['order_id'],'decision':r['decision'],'amount':float(r['amount']),'created_at':r['created_at'].isoformat(),'decided_at':r['decided_at'].isoformat() if r['decided_at'] else None} for r in rows]
