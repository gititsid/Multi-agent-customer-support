"""Out-of-scope agent: a fixed, polite reply for questions unrelated to BareONN. No LLM call."""
import rius
from app.db import event

REPLY = ('Sorry, I can only help with BareONN products, orders, deliveries, returns and our policies, plus simple '
         'skin, hair and body-care tips. Is there something BareONN-related I can help you with?')


@rius.observe
def out_of_scope_agent(s):
    event(s['thread_id'], 'out_of_scope', {})
    return {'answer': REPLY}
