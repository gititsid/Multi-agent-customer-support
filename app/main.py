"""FastAPI API: real cloud services, durable conversation, isolated Pinecone memory."""
import uuid, json, logging
from pathlib import Path
import rius
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.types import Command
from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from app.config import settings
from app.db import init, connect, message, event, policies, history, save_fact, facts
from app.services.guardrails import validate
from app.services.facts import extract_facts
from app.services.memory import seed_policies, upsert_fact, index
from app.agents.workflow import build


BASE = Path(__file__).parent
app = FastAPI(title='Enterprise Multi-Agent Support')
app.mount('/static', StaticFiles(directory=BASE/'static'), name='static')
templates = Jinja2Templates(directory=BASE/'templates')
workflow = None
_checkpoint_context = None



@app.on_event('startup')
def startup():
    global workflow, _checkpoint_context
    if not settings.database_url: raise RuntimeError('DATABASE_URL is required')
    init()
    if settings.rius_api_key:
        rius.init(api_key=settings.rius_api_key, service_name=settings.rius_service_name,
                  capture_content=settings.rius_capture_content)
    _checkpoint_context = PostgresSaver.from_conn_string(settings.database_url)
    checkpointer = _checkpoint_context.__enter__()
    checkpointer.setup()
    workflow = build(checkpointer)
    # Fail startup loudly if Pinecone/Bedrock ingestion cannot initialize.
    result = seed_policies(policies())
    event('system', 'knowledge_seeded', result)



@app.on_event('shutdown')
def shutdown():
    if _checkpoint_context is not None: _checkpoint_context.__exit__(None,None,None)

class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    thread_id: str | None = None

class ApprovalRequest(BaseModel):
    thread_id: str
    approved: bool

def view(thread_id):
    state = workflow.get_state({'configurable': {'thread_id': thread_id}})
    if state.interrupts:
        return {'thread_id':thread_id,'status':'approval_required','approval':state.interrupts[0].value}
    return {'thread_id':thread_id,'status':'completed',
            'answer':state.values.get('answer','No response available.')}

@app.get('/')
def home(request: Request): return templates.TemplateResponse(request, 'index.html', {})

@app.post('/api/chat')
@rius.observe
def chat(req: ChatRequest):
    thread = req.thread_id or str(uuid.uuid4())
    if req.thread_id:
        old = workflow.get_state({'configurable': {'thread_id': thread}})
        if old.interrupts:
            raise HTTPException(409,'Resolve pending human approval before sending another message.')
    try:
        validate(req.question)
    except ValueError as e:
        event(thread,'guardrail_blocked',{'reason':str(e)})
        return {'thread_id':thread,'status':'completed','answer':'I cannot help with that request.'}
    try:
        # Explicit facts are persisted in Postgres and Pinecone. Do not swallow vector errors.
        extracted = extract_facts(req.question)
        for key,value in extracted.items():
            upsert_fact(thread,key,value)
            save_fact(thread,key,value)
        message(thread,'user',req.question)
        workflow.invoke({'question':req.question,'thread_id':thread},
                        config={'configurable':{'thread_id':thread}})
        result = view(thread)
        if result['status']=='completed': message(thread,'assistant',result['answer'])
        return result
    except Exception as e:
        logging.getLogger(__name__).exception('Chat workflow failed')
        event(thread,'error',{'error_type':type(e).__name__,'message':str(e)[:300]})
        raise HTTPException(500,'Workflow failed; inspect server logs and /api/events/{thread_id}.')


@app.post('/api/approve')
@rius.observe
def approve(req: ApprovalRequest):
    state = workflow.get_state({'configurable':{'thread_id':req.thread_id}})
    if not state.interrupts: raise HTTPException(409,'No pending approval for this case')
    try:
        workflow.invoke(Command(resume={'approved':req.approved}),
                        config={'configurable':{'thread_id':req.thread_id}})
    except Exception:
        logging.getLogger(__name__).exception('Approval workflow failed')
        raise HTTPException(500,'Approval failed; inspect server logs.')
    result = view(req.thread_id)
    if result['status']=='completed': message(req.thread_id,'assistant',result['answer'])
    return result


@app.get('/api/events/{thread_id}')
def events(thread_id: str):
    with connect() as c:
        rows=c.execute('SELECT kind,detail,created_at FROM events WHERE thread_id=%s ORDER BY created_at',(thread_id,)).fetchall()
    return [{'kind':r['kind'],'detail':r['detail'],'created_at':r['created_at'].isoformat()} for r in rows]

@app.get('/api/health')
def health():
    return {'ok':workflow is not None,'index':settings.pinecone_index,'semantic_memory_namespace':'customer-memory'}

@app.get('/api/knowledge')
def knowledge():
    return {'documents':[{'id':d['id'],'title':d['title']} for d in policies()], 'source':'pinecone'}

@app.get('/api/orders')
def orders():
    # Local teaching dashboard only: protect this endpoint before internet deployment.
    with connect() as c:
        rows=c.execute('SELECT id,status,amount,refunded FROM orders ORDER BY id').fetchall()
    return {'orders':[dict(r,amount=float(r['amount'])) for r in rows]}

@app.get('/api/history/{thread_id}')
def conversation_history(thread_id: str): return history(thread_id)

@app.get('/api/memory/{thread_id}')
def memory_info(thread_id: str):
    # Never expose this unauthenticated in public deployments.
    return {'thread_id':thread_id,'facts':facts(thread_id),
            'namespace':'customer-memory','index':settings.pinecone_index}

@app.get('/api/refund-requests/{thread_id}')
def refund_requests(thread_id: str):
    # Development-only: do not expose this endpoint without authentication.
    with connect() as c:
        rows=c.execute('SELECT id,order_id,decision,amount,created_at,decided_at FROM refund_requests WHERE thread_id=%s ORDER BY created_at DESC',(thread_id,)).fetchall()
    return [{'id':str(r['id']),'order_id':r['order_id'],'decision':r['decision'],'amount':float(r['amount']),'created_at':r['created_at'].isoformat(),'decided_at':r['decided_at'].isoformat() if r['decided_at'] else None} for r in rows]
