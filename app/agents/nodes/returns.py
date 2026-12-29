"""Returns agent: decides return and refund requests with the POL-RET-02 rules in app.domain.rules.

Eligible requests go to human approval, reactions and lost parcels go to escalation, and everything
else gets the policy's explanation or a follow-up question. The LLM only extracted the inputs.
A return creates a refund request, so it needs a sign-in, and a customer only reaches their own orders.
Without an order ID, the customer's recent deliveries are used. A skin reaction always goes to the safety
specialist, signed in or not.
"""
from datetime import datetime, timezone
import rius
from app.agents.nodes.orders import awaiting
from app.db import customer_orders, event, get_order, is_first_order
from app.domain.rules import (RESOLUTION_LABELS, REVERSE_PICKUP_FEE, SKIN_REACTION, orders_for_request,
                              return_eligibility, rupees)
from app.domain.tracking import NO_ORDERS, invalid_order_id_reply, order_list_reply

ESCALATE_AS = {'skin_reaction': 'safety', 'lost_parcel': 'lost_parcel'}
SIGN_IN = ('To return an order or ask for a refund, please sign in first with the "Signed in as" menu at the top. '
           "As a guest I can check an order's status if you share its order ID.")


def approval_summary(order, elig):
    """One line for the human reviewer."""
    text = f"{RESOLUTION_LABELS[elig.code]}: {order['product']}. Refund {rupees(elig.refund_amount)}"
    if 'original_payment' in elig.refund_options:
        text += (f" as store credit, or {rupees(elig.refund_amount - REVERSE_PICKUP_FEE)} to "
                 f"{order['payment_mode']} after the pickup fee")
    elif elig.refund_options == ('store_credit',):
        text += ' as store credit'
    return text + '.'


def _event(s, status, code=None, order_id=None, **lookup):
    """lookup says how the order was found ('order_id' or 'account'); an account lookup records how many orders
    matched, but not the IDs of the customer's other orders."""
    event(s['thread_id'], 'returns_agent', {'order_id': order_id, 'reason': s.get('return_reason'),
                                            'opened': s.get('opened'), 'status': status, 'code': code,
                                            'signed_in': bool(s.get('customer_id')), **lookup})


def _waiting(s, choices=None):
    """Wait for an order ID or a list number, keeping the reason and seal status the customer already gave."""
    return awaiting('return', 'order_id', choices=choices, return_reason=s.get('return_reason'),
                    opened=s.get('opened'))


def _decide(s, order, now, **lookup):
    """Decide a return for one order with the POL-RET-02 rules."""
    reason, opened, oid = s.get('return_reason'), s.get('opened'), order['id']
    elig = return_eligibility(order, reason, opened, now, is_first_order(order))
    _event(s, elig.status, elig.code, oid, **lookup)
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


def _from_account(s, customer, now):
    """For "return my order" without an order ID: the customer's orders delivered within RETURN_LOOKUP_WINDOW that
    aren't refunded, from one query. One is handled as if the customer had named it and several are listed. With none,
    the newest delivered order (else the newest order) gets the normal reply, which says why it can't be returned."""
    orders = customer_orders(customer)
    matches = orders_for_request(orders, 'return', now)
    if len(matches) == 1:
        return {'order_id': matches[0]['id'], **_decide(s, matches[0], now, lookup='account', matches=1)}
    if matches:
        _event(s, 'listed', lookup='account', matches=len(matches))
        return {'answer': order_list_reply(matches, 'return', now),
                'awaiting': _waiting(s, [o['id'] for o in matches])}
    fallback = next((o for o in orders if o.get('delivered_at')), orders[0] if orders else None)
    if fallback:
        return {'order_id': fallback['id'], **_decide(s, fallback, now, lookup='account', matches=0)}
    _event(s, 'no_orders', lookup='account', matches=0)
    return {'answer': NO_ORDERS}


@rius.observe
def returns_agent(s):
    oid, customer = s.get('order_id'), s.get('customer_id')
    if s.get('return_reason') == 'skin_reaction':
        # Before the sign-in and order checks: the safety workflow must always run.
        _event(s, 'escalate', 'skin_reaction', oid or None)
        return {'escalation': {'reason': 'safety', 'summary': f"{SKIN_REACTION} Customer said: {s['question']}"}}
    if not customer:
        _event(s, 'sign_in_required', order_id=oid or None)
        return {'answer': SIGN_IN}
    if s.get('unreadable_order_id'):
        _event(s, 'unreadable_order_id')
        return {'answer': invalid_order_id_reply(s['unreadable_order_id']), 'awaiting': _waiting(s)}
    now = datetime.now(timezone.utc)
    if not oid:
        return _from_account(s, customer, now)
    order = get_order(oid, customer)
    if not order:
        # Same reply for a wrong ID and another customer's order; the bad ID doesn't carry over.
        _event(s, 'not_found', order_id=oid, lookup='order_id')
        return {'answer': f'I could not find order {oid} on your account. Please check the order ID.', 'order_id': '',
                'awaiting': _waiting(s)}
    return _decide(s, order, now, lookup='order_id')
