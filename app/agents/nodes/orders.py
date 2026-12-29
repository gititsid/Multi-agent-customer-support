"""Order agent: status questions, plus cancellations and delivery-detail changes under POL-CAN-03.

A signed-in customer only reaches their own orders, and a request without an order ID uses their recent orders:
one query, then the orders whose status allows the request. A guest can only check an order's status by its ID:
order IDs are sequential and easy to guess, so cancelling or changing an order needs a sign-in. Allowed
cancellations and changes go to human approval. A post-dispatch address fix is only a best-effort courier
request, so it becomes an escalation ticket instead.
"""
from datetime import datetime, timezone
import rius
from app.db import customer_orders, event, get_order
from app.domain.rules import (CHANGE_LABELS, OPEN_STATUSES, cancellation_eligibility, modification_eligibility,
                              normalise_new_value, orders_for_request, rupees)
from app.domain.tracking import NO_ORDERS, invalid_order_id_reply, order_list_reply, tracking_reply

READ_ONLY = ('status', 'list', 'other')  # the order actions a guest may ask for
ASK_ORDER_ID = 'Please share your order ID. It looks like BO-1000XX.'
GUEST_HINT = ' Or sign in with the "Signed in as" menu at the top, and I can find your orders for you.'
SIGN_IN = ('To cancel or change an order, please sign in first with the "Signed in as" menu at the top. '
           "As a guest I can check an order's status if you share its order ID.")
LIST_SIGN_IN = ('To see your orders, please sign in with the "Signed in as" menu at the top. '
                "As a guest I can check an order's status if you share its order ID.")
NOTHING_IN_PROGRESS = ('You have no orders in progress right now. To return a delivered item, just ask me to '
                       'start a return.')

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


def awaiting(action, need, order_id=None, **details):
    """What the agent just asked the customer for, so the router can read the reply as the answer. Details the
    request already had are kept for the reply: choices (the listed order IDs, in list order), new_value (a valid
    value the customer already gave), and for a return its return_reason and opened. Missing details are left out."""
    return {'action': action, 'need': need, 'order_id': order_id,
            **{k: v for k, v in details.items() if v is not None and v != []}}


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


def _event(s, action, lookup, order_id=None, found=False, **extra):
    """lookup says how the order was looked for: 'order_id', 'account', 'ask_order_id' or 'sign_in_required'.
    An account lookup records how many orders matched, but not the IDs of the customer's other orders."""
    event(s['thread_id'], 'order_agent', {'order_id': order_id, 'found': found, 'action': action,
                                          'signed_in': bool(s.get('customer_id')), 'lookup': lookup, **extra})


def _not_found(oid, action, signed_in):
    """The same reply for a wrong ID and for another customer's order. order_id is cleared so the bad ID
    doesn't carry over to the next turn."""
    if signed_in:
        text = (f'I could not find order {oid} on your account. Please check the order ID, or ask '
                '"where is my order?" to see your recent orders.')
    else:
        text = f'I could not find order {oid}. Please check the order ID.'
    return {'answer': text, 'order_id': '', 'awaiting': awaiting(action, 'order_id')}


def _from_account(s, customer, action):
    """A signed-in request without an order ID: one query for the customer's recent orders, then the orders whose
    status allows the request. One match is handled as if the customer had named it; several are listed."""
    orders = customer_orders(customer)
    matches = orders_for_request(orders, action)
    if len(matches) == 1:
        order = matches[0]
        _event(s, action, 'account', order['id'], True, matches=1)
        return {'order_id': order['id'], **_act(s, order, action)}
    if matches:
        _event(s, action, 'account', matches=len(matches))
        change = CHANGES.get(action)
        value = normalise_new_value(change, s.get('new_value')) if change else None
        return {'answer': order_list_reply(matches, action, datetime.now(timezone.utc)),
                'awaiting': awaiting(action, 'order_id', choices=[o['id'] for o in matches], new_value=value)}
    # No order allows this cancellation or change: the policy says why for the newest order still in progress.
    in_progress = None if action in READ_ONLY else next((o for o in orders if o['status'] in OPEN_STATUSES), None)
    _event(s, action, 'account', in_progress and in_progress['id'], False, matches=0)
    if in_progress:
        return {'order_id': in_progress['id'], **_act(s, in_progress, action)}
    return {'answer': NOTHING_IN_PROGRESS if orders else NO_ORDERS}


def _list_orders(s, customer):
    """For "Do I have any delivered orders?": the customer's recent orders with their status, from one query. A number
    or an order ID in the reply shows that order's full tracking."""
    if not customer:
        _event(s, 'list', 'sign_in_required')
        return {'answer': LIST_SIGN_IN, 'awaiting': awaiting('status', 'order_id')}
    orders = customer_orders(customer)
    if len(orders) == 1:
        _event(s, 'list', 'account', orders[0]['id'], True, matches=1)
        return {'order_id': orders[0]['id'], **_act(s, orders[0], 'status')}
    _event(s, 'list', 'account', matches=len(orders))
    if not orders:
        return {'answer': NO_ORDERS}
    return {'answer': order_list_reply(orders, 'list', datetime.now(timezone.utc)),
            'awaiting': awaiting('status', 'order_id', choices=[o['id'] for o in orders])}


def _act(s, order, action):
    if action == 'cancel':
        return {'order': order, **_cancel(s, order)}
    if action in CHANGES:
        return {'order': order, **_modify(s, order, action)}
    # Only the signed-in owner sees the product, courier and tracking number.
    detailed = bool(s.get('customer_id'))
    return {'order': order, 'answer': tracking_reply(order, datetime.now(timezone.utc), detailed)}


@rius.observe
def order_agent(s):
    oid, customer = s.get('order_id'), s.get('customer_id')
    action = s.get('order_action') or 'status'
    if not customer and action not in READ_ONLY:
        _event(s, action, 'sign_in_required', oid or None)
        return {'answer': SIGN_IN}
    if s.get('unreadable_order_id'):
        # Never guess another order: wait for the corrected ID, which continues the same request.
        _event(s, action, 'unreadable_order_id')
        return {'answer': invalid_order_id_reply(s['unreadable_order_id']), 'awaiting': awaiting(action, 'order_id')}
    if action == 'list':
        return _list_orders(s, customer)
    if not oid and customer:
        return _from_account(s, customer, action)
    if not oid:
        _event(s, action, 'ask_order_id')
        return {'answer': ASK_ORDER_ID + GUEST_HINT, 'awaiting': awaiting(action, 'order_id')}
    order = get_order(oid, customer)
    _event(s, action, 'order_id', oid, bool(order))
    if not order:
        return _not_found(oid, action, bool(customer))
    return _act(s, order, action)
