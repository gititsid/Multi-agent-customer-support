"""Memory node: loads the thread's memory row and recent messages at the start of every turn, in one query."""
import rius
from app import db
# HISTORY_LIMIT is shared with knowledge_agent; messages older than it are folded into the summary.
from app.services.memory import HISTORY_LIMIT, normalise, set_fields, summary_due


@rius.observe
def load_memory(s):
    # On a follow-up, /api/chat already ran this query to check the thread's owner, so reuse its result.
    ctx = s.get('turn_context') or db.turn_context(s['thread_id'], history_limit=HISTORY_LIMIT)
    profile = normalise(ctx['memory'])
    db.event(s['thread_id'], 'memory_loaded', {'fields': set_fields(profile), 'notes': len(profile['notes']),
                                               'has_summary': bool(profile['thread_summary'])})
    # turn_context is cleared so it is never kept in the checkpoint.
    return {'profile': profile, 'history': ctx['history'], 'summary_due': summary_due(ctx['unsummarised']),
            'turn_context': None}
