"""Order agent: status questions, plus cancellations and delivery-detail changes under POL-CAN-03.

Allowed cancellations and changes go to human approval. A post-dispatch address fix is only a
best-effort courier request, so it becomes an escalation ticket instead.
"""
import rius
from app.db import event, get_order
from app.domain.rules import (CHANGE_LABELS, cancellation_eligibility, modification_eligibility,
                              normalise_new_value, rupees)

CHANGES = {'modify_address': 'address', 'modify_pincode': 'pincode', 'modify_phone': 'phone',
           'modify_product': 'product', 'modify_payment': 'payment'}
ASK_FOR = {
    'address': 'What is the corrected delivery address? Please include the flat or house number and street.',
    'pincode': 'What is the new 6-digit pin code?',
    'phone': 'What is the new phone number? Please send the 10-digit mobile number.',
}
INVALID = {
    'address': 'That address looks incomplete. Please send the full corrected address.',
    'pincode': "That doesn't look like a valid 6-digit pin code. Please send it again.",
    'phone': "That doesn't look like a 10-digit Indian mobile number. Please send it again.",
}


def status_reply(order):
    return f"Order {order['id']} status: {order['status']}. Amount: ₹{order['amount']:.2f}."


def _cancel(s, order):
    elig = cancellation_eligibility(order)
    if elig.status == 'escalate':
        return {'escalation': {'reason': 'lost_parcel', 'summary': f"{elig.message} Customer asked: {s['question']}"}}
    if elig.status != 'eligible':
        return {'answer': elig.message}
    refund = f'refund {rupees(elig.refund_amount)}' if elig.refund_amount else 'cash on delivery, nothing to refund'
    return {'pending_action': {
        'action_type': 'cancel', 'order_id': order['id'], 'amount': elig.refund_amount,
        'summary': f"Cancel before dispatch: {order['product']} ({order['payment_mode']}), {refund}.",
        'payload': {'resolution': elig.code, 'message': elig.message}}}


def awaiting(action, need, order_id=None):
    """What the agent just asked the customer for, so the router can read the reply as the answer."""
    return {'action': action, 'need': need, 'order_id': order_id}


def _modify(s, order, action):
    change = CHANGES[action]
    elig = modification_eligibility(order, change)
    if elig.status == 'ineligible':
        return {'answer': elig.message}
    value = normalise_new_value(change, s.get('new_value'))
    oid = order['id']
    if value is None:
        return {'answer': INVALID[change] if s.get('new_value') else ASK_FOR[change],
                'awaiting': awaiting(action, 'value', oid)}
    if elig.status == 'escalate':
        return {'escalation': {'reason': 'address_update', 'summary': f"Address fix for {oid} ({order['status']}): {value}"}}
    if elig.field == 'alternate_phone':
        label = 'alternate contact number'
        done = f'{value} is now an alternate contact number for order {oid}; it syncs with the courier within 24 hours.'
    else:
        label = CHANGE_LABELS[change]
        done = f'The {label} for order {oid} is now {value}.'
    return {'pending_action': {
        'action_type': 'modify', 'order_id': oid, 'amount': 0.0,
        'summary': f"Change the {label} on {oid} ({order['status']}) to: {value}",
        'payload': {'change': change, 'field': elig.field, 'value': value, 'resolution': elig.code, 'message': done}}}


@rius.observe
def order_agent(s):
    tid, oid = s['thread_id'], s.get('order_id')
    action = s.get('order_action') or 'status'
    order = get_order(oid) if oid else None
    event(tid, 'order_agent', {'order_id': oid, 'found': bool(order), 'action': action})
    if not oid:
        return {'answer': 'Please share your order ID. It looks like BO-1000XX.', 'awaiting': awaiting(action, 'order_id')}
    if not order:
        return {'answer': f'I could not find order {oid}. Please check the order ID.',
                'awaiting': awaiting(action, 'order_id')}
    if action == 'cancel':
        return {'order': order, **_cancel(s, order)}
    if action in CHANGES:
        return {'order': order, **_modify(s, order, action)}
    return {'order': order, 'answer': status_reply(order)}
