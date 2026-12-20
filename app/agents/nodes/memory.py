"""Memory node: loads the thread's long-term memories at the start of every turn."""
import rius
from app.db import event
from app.services.memory import load_memories


@rius.observe
def load_memory(s):
    memories, strategy = load_memories(s['thread_id'], s['question'])
    event(s['thread_id'], 'memory_loaded', {'count': len(memories), 'strategy': strategy})
    return {'memories': memories}
