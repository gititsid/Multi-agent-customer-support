"""LLM router: one structured call per turn decides the intent and extracts the order details."""
import re
from typing import Literal
import rius
from pydantic import BaseModel, Field
from app.agents import prompts
from app.db import event, history
from app.services.llm import structured

ORDER_RE = re.compile(r'\bBO[- ]?(\d{6})\b', re.I)
HISTORY_TURNS = 6

ROUTES = {'product': 'knowledge_agent', 'policy': 'knowledge_agent', 'general': 'knowledge_agent',
          'order': 'order_agent', 'returns': 'returns_agent', 'escalation': 'escalation_agent'}


class RouterDecision(BaseModel):
    """How to handle the customer's latest message."""
    intent: Literal['product', 'policy', 'order', 'returns', 'escalation', 'general']
    order_id: str | None = Field(None, description='Order ID such as BO-100004, only if the customer gave one')
    topic: Literal['shipping', 'payment', 'returns', 'cancellation', 'product', 'verification', 'company', 'none'] = 'none'
    order_action: Literal['status', 'cancel', 'modify_address', 'modify_phone', 'modify_pincode',
                          'modify_product', 'modify_payment', 'other'] | None = None
    new_value: str | None = Field(None, description='New address, pin code or phone number given by the customer')
    return_reason: Literal['change_of_mind', 'damaged', 'wrong_item', 'expired', 'defect', 'first_order_dislike',
                           'skin_reaction', 'unknown'] | None = None
    opened: bool | None = Field(None, description='True if opened or used, false if sealed, null if not stated')
    escalation_reason: Literal['wants_human', 'safety', 'complaint', 'refund_delay', 'lost_parcel', 'other'] | None = None


def find_order_ids(text):
    """Order IDs in text, normalised to BO-123456, in order of appearance."""
    return [f'BO-{m.group(1)}' for m in ORDER_RE.finditer(text or '')]


def _recent_history(thread_id, question):
    """The last few messages before this one. /api/chat stores the question before the graph runs."""
    prior = history(thread_id, limit=HISTORY_TURNS + 1)
    if prior and prior[-1]['role'] == 'user' and prior[-1]['content'] == question:
        prior = prior[:-1]
    return prior[-HISTORY_TURNS:]


def _router_input(prior, question):
    return f'Earlier conversation (oldest first):\n{prompts.transcript(prior)}\n\nLatest customer message:\n{question}'


def _pick_order_id(llm_id, question, prior, previous):
    """Trust the LLM's order ID only if someone actually wrote it; else the ID in this message; else the last one."""
    in_question = find_order_ids(question)
    mentioned = set(in_question).union(*(find_order_ids(m['content']) for m in prior))
    normalised = find_order_ids(llm_id)
    if normalised and normalised[0] in mentioned:
        return normalised[0]
    return in_question[0] if in_question else (previous or '')


@rius.observe
def router(s):
    q, tid = s['question'], s['thread_id']
    prior = _recent_history(tid, q)
    try:
        decision = structured(RouterDecision, prompts.ROUTER, _router_input(prior, q))
    except Exception as e:
        decision = RouterDecision(intent='general')
        event(tid, 'router_fallback', {'error_type': type(e).__name__, 'message': str(e)[:200]})
    order_id = _pick_order_id(decision.order_id, q, prior, s.get('order_id'))
    fields = decision.model_dump(exclude={'order_id', 'new_value'})
    event(tid, 'router', {**fields, 'order_id': order_id, 'has_new_value': bool(decision.new_value)})
    return {**fields, 'new_value': decision.new_value, 'order_id': order_id,
            # Reset per-turn results so nothing leaks from the previous turn's checkpoint.
            'order': None, 'passages': [], 'escalation': None, 'pending_action': None, 'decision': '', 'answer': ''}


def route(s):
    return ROUTES.get(s.get('intent'), 'knowledge_agent')
