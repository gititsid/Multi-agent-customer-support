"""Returns agent: decides return and refund requests with the POL-RET-02 rules in app.domain.rules.

Eligible requests go to human approval, reactions and lost parcels go to escalation, and everything
else gets the policy's explanation or a follow-up question. The LLM only extracted the inputs.
"""
from datetime import datetime, timezone
import rius
from app.db import event, get_order, is_first_order
from app.domain.rules import RESOLUTION_LABELS, REVERSE_PICKUP_FEE, return_eligibility, rupees

ESCALATE_AS = {'skin_reaction': 'safety', 'lost_parcel': 'lost_parcel'}


def approval_summary(order, elig):
    """One line for the human reviewer."""
    text = f"{RESOLUTION_LABELS[elig.code]}: {order['product']}. Refund {rupees(elig.refund_amount)}"
    if 'original_payment' in elig.refund_options:
        text += (f" as store credit, or {rupees(elig.refund_amount - REVERSE_PICKUP_FEE)} to "
                 f"{order['payment_mode']} after the pickup fee")
    elif elig.refund_options == ('store_credit',):
        text += ' as store credit'
    return text + '.'


@rius.observe
def returns_agent(s):
    tid, oid = s['thread_id'], s.get('order_id')
    if not oid:
        return {'answer': 'Please share the order ID for the item you want to return. It looks like BO-100004.'}
    order = get_order(oid)
    if not order:
        return {'answer': f'I could not find order {oid}. Please check the order ID.'}
    reason, opened = s.get('return_reason'), s.get('opened')
    elig = return_eligibility(order, reason, opened, datetime.now(timezone.utc), is_first_order(order))
    event(tid, 'returns_agent', {'order_id': oid, 'reason': reason, 'opened': opened,
                                 'status': elig.status, 'code': elig.code})
    if elig.status == 'eligible':
        return {'order': order, 'pending_action': {
            'action_type': 'refund', 'order_id': oid, 'amount': elig.refund_amount,
            'summary': approval_summary(order, elig),
            'payload': {'reason': reason, 'opened': opened, 'resolution': elig.code,
                        'refund_options': list(elig.refund_options), 'message': elig.message}}}
    if elig.status == 'escalate':
        return {'order': order, 'escalation': {'reason': ESCALATE_AS.get(elig.code, 'other'),
                                               'summary': f"{elig.message} Customer said: {s['question']}"}}
    return {'order': order, 'answer': elig.message}
