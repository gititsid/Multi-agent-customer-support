"""Memory node: loads the thread's long-term memories and recent messages at the start of every turn."""
import rius
from app import db
from app.services.memory import FULL_LOAD_LIMIT, load_memories

HISTORY_LIMIT = 10


@rius.observe
def load_memory(s):
    ctx = db.turn_context(s['thread_id'], memory_limit=FULL_LOAD_LIMIT + 1, history_limit=HISTORY_LIMIT)
    memories, strategy = load_memories(s['thread_id'], s['question'], rows=ctx['memories'])
    db.event(s['thread_id'], 'memory_loaded', {'count': len(memories), 'strategy': strategy})
    return {'memories': memories, 'history': ctx['history']}
