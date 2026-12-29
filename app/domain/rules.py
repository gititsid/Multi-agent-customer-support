"""BareONN support policy rules as plain data and pure functions (no I/O).

Sources: Returns, Refunds & Hygiene Policy (POL-RET-02), Order Cancellation & Modification Policy
(POL-CAN-03) and Customer Verification & Human Escalation Policy (POL-ESC-06). The agents decide
with these functions; the LLM never does.
"""
import re
from dataclasses import dataclass
from datetime import timedelta

SUPPORT_CONTACT = ('Live agents are available Monday to Saturday, 9:00 AM – 8:00 PM IST, '
                   'on +91-99999-99999 or support@bareonn.in.')

# POL-ESC-06 Table 2: P1 critical safety, P2 financial/legal and logistics exceptions, P3 customer requests.
ESCALATION_PRIORITY = {
    'safety': 'P1',
    'refund_delay': 'P2',
    'complaint': 'P2',
    'lost_parcel': 'P2',
    'address_update': 'P3',
    'wants_human': 'P3',
    'other': 'P3',
}

# POL-RET-02 §2–§4 and the §9 quick reference.
RETURN_WINDOW = timedelta(days=7)          # unopened, factory-sealed products
CLAIM_WINDOWS = {                          # zero-cost exceptions (Table 1)
    'damaged': timedelta(hours=48),
    'wrong_item': timedelta(hours=48),
    'expired': timedelta(days=7),
    'defect': timedelta(days=14),
}
FIRST_ORDER_WINDOW = timedelta(days=14)
# "Return my order" without an order ID looks at orders delivered within the longest of these windows (14 days).
RETURN_LOOKUP_WINDOW = max(RETURN_WINDOW, FIRST_ORDER_WINDOW, *CLAIM_WINDOWS.values())
FIRST_ORDER_CAP = 349.0
REVERSE_PICKUP_FEE = 49.0

# POL-RET-02 Table 2, by original payment method.
REFUND_TIMELINES = {
    'UPI': '2–4 business days',
    'Card': '5–7 business days',
    'NetBanking': '3–5 business days',
    'Wallet': '3–5 business days',
    'COD': ('2–3 business days after you enter your UPI ID or bank details '
            'in the secure payout link we send by SMS and email'),
}

RESOLUTION_LABELS = {
    'standard_return': 'Standard return (sealed, within 7 days)',
    'first_order_guarantee': 'First-Order Satisfaction Guarantee (store credit only, max ₹349)',
    'transit_damage': 'Transit damage or leakage (within 48 hours)',
    'wrong_item': 'Wrong item delivered (within 48 hours)',
    'expired': 'Expired or near-expiry product (within 7 days)',
    'manufacturing_defect': 'Manufacturing defect (within 14 days, QA review)',
}
_CLAIM_CODES = {'damaged': 'transit_damage', 'wrong_item': 'wrong_item', 'expired': 'expired',
                'defect': 'manufacturing_defect'}
_CLAIM_NAMES = {'damaged': 'Damage, leakage and broken-pump claims', 'wrong_item': 'Wrong-item claims',
                'expired': 'Expired or near-expiry products', 'defect': 'Manufacturing defects'}
_WINDOW_TEXT = {'damaged': '48 hours', 'wrong_item': '48 hours', 'expired': '7 days', 'defect': '14 days'}


@dataclass(frozen=True)
class Eligibility:
    status: str                  # eligible | ineligible | needs_info | escalate
    code: str                    # machine-readable outcome, e.g. 'standard_return' or 'final_sale'
    message: str                 # customer-facing explanation (what happens next, or why not)
    refund_amount: float = 0.0
    refund_options: tuple = ()
    field: str | None = None     # orders column a modification changes


def rupees(amount):
    return f'₹{amount:,.2f}'


def refund_timeline(payment_mode):
    return REFUND_TIMELINES.get(payment_mode, '2–7 business days depending on the payment method')


def _ago(age):
    days = age.days
    return 'today' if days == 0 else ('1 day ago' if days == 1 else f'{days} days ago')


def _not_delivered(order):
    oid, status = order['id'], order.get('status')
    if status == 'Order Placed':
        return (f"Order {oid} hasn't shipped yet, so there is nothing to return. While it is in Order Placed "
                'status you can cancel it free of charge instead.')
    if status in ('Packed', 'In Transit', 'Out for Delivery'):
        return (f"Order {oid} hasn't been delivered yet ({status}). If you no longer want it, refuse the parcel at "
                "the doorstep without opening it or sharing the delivery OTP. Once it is back at our warehouse, "
                'prepaid orders are refunded to the original payment method within 5–7 business days.')
    return f"Order {oid} hasn't been delivered, so it can't be returned."


def _claim(order, reason):
    """Zero-cost exceptions: BareONN's fault, so the seal and Final Sale rules don't apply."""
    amount = order['amount']
    texts = {
        'transit_damage': (f'You can choose a free express replacement or a full refund of {rupees(amount)}, including '
                           'any shipping or COD fee. No return pickup is needed. Please share 2–3 photos or a short '
                           'video showing the shipping label and the damage.'),
        'wrong_item': (f'We will pick up the wrong item for free and send the correct product, or refund '
                       f'{rupees(amount)} in full. Please share a photo of the item next to the shipping label.'),
        'expired': (f'You can choose a free replacement or a full refund of {rupees(amount)}. Please share a clear '
                    'photo of the batch code and expiry date printed on the bottle.'),
        'manufacturing_defect': ('Our Mumbai QA team reviews it within 48 business hours, then sends a free replacement '
                                 f'or a full refund of {rupees(amount)}. Please share a photo or video of the problem '
                                 'and the batch code.'),
    }
    code = _CLAIM_CODES[reason]
    return Eligibility('eligible', code, texts[code], amount, ('replacement', 'full_refund'))


def _first_order_guarantee(order, age, is_first_order, reason):
    oid = order['id']
    if not is_first_order:
        return Eligibility('ineligible', 'not_first_order' if reason == 'first_order_dislike' else 'opened',
                           "Opened products can't be returned for hygiene reasons. The only exception is our "
                           "First-Order Satisfaction Guarantee, which covers a customer's first delivered BareONN "
                           f'order, and order {oid} is not your first.')
    if age > FIRST_ORDER_WINDOW:
        return Eligibility('ineligible', 'guarantee_window_closed',
                           'The First-Order Satisfaction Guarantee must be claimed within 14 days of delivery. '
                           f'Order {oid} was delivered {_ago(age)}.')
    credit = min(order['amount'], FIRST_ORDER_CAP)
    return Eligibility('eligible', 'first_order_guarantee',
                       f'You will get {rupees(credit)} as BareONN Store Credit under our First-Order Satisfaction '
                       'Guarantee, valid for 90 days. No return pickup is needed. Please share one photo of the bottle '
                       'showing the batch number.', credit, ('store_credit',))


SKIN_REACTION = "A skin reaction isn't handled as a routine return. It goes to our Quality & Safety Specialist."


def return_eligibility(order, reason, opened, now, is_first_order):
    """Decide a return or refund request for a delivered order (POL-RET-02)."""
    oid, reason = order['id'], reason or 'unknown'
    if reason == 'skin_reaction':
        return Eligibility('escalate', 'skin_reaction', SKIN_REACTION)
    if order.get('refunded'):
        return Eligibility('ineligible', 'already_refunded', f'Order {oid} has already been refunded.')
    if order.get('status') == 'Cancelled':
        return Eligibility('ineligible', 'cancelled', f'Order {oid} was cancelled, so there is nothing to return.')
    if order.get('status') == 'Lost in transit':
        return Eligibility('escalate', 'lost_parcel', f'Order {oid} is marked lost in transit.')
    if not order.get('delivered'):
        return Eligibility('ineligible', 'not_delivered', _not_delivered(order))
    if not order.get('delivered_at'):
        return Eligibility('escalate', 'delivery_date_unknown',
                           f"I can't confirm when order {oid} was delivered, so a specialist needs to review this return.")
    age = now - order['delivered_at']
    if reason == 'unknown':
        return Eligibility('needs_info', 'reason_needed',
                           f"I can help with that. Why would you like to return order {oid}: you changed your mind, it "
                           'arrived damaged or leaking, it is the wrong item, it is expired, or the product seems '
                           'defective? And is the bottle still factory-sealed?')
    if reason in CLAIM_WINDOWS:
        if age <= CLAIM_WINDOWS[reason]:
            return _claim(order, reason)
        return Eligibility('ineligible', 'claim_window_closed',
                           f'{_CLAIM_NAMES[reason]} must be reported within {_WINDOW_TEXT[reason]} of delivery. '
                           f'Order {oid} was delivered {_ago(age)}, so it can no longer be claimed.')
    # From here on the return is voluntary (change of mind or dislike), so Final Sale items are excluded.
    if order.get('final_sale'):
        return Eligibility('ineligible', 'final_sale',
                           f"Order {oid} was a Final Sale / Clearance item, so it can't be returned unless it arrived "
                           'damaged or expired.')
    if opened is True:
        return _first_order_guarantee(order, age, is_first_order, reason)
    if opened is None:
        return Eligibility('needs_info', 'seal_status_needed',
                           'Is the product still factory-sealed and unused? Sealed products can be returned within '
                           '7 days of delivery; opened ones only under our First-Order Satisfaction Guarantee.')
    if age > RETURN_WINDOW:
        return Eligibility('ineligible', 'return_window_closed',
                           f'Standard returns are accepted within 7 calendar days of delivery. Order {oid} was '
                           f'delivered {_ago(age)}, so the return window has closed.')
    amount = order['amount']
    return Eligibility('eligible', 'standard_return',
                       'A free reverse pickup will be scheduled within 2–4 business days; please keep the product '
                       'sealed. After our quality check at the Mumbai hub, you will get either '
                       f'{rupees(amount)} as BareONN Store Credit (instant), or '
                       f'{rupees(amount - REVERSE_PICKUP_FEE)} to your original payment method after the ₹49 reverse '
                       f"pickup fee ({refund_timeline(order.get('payment_mode'))}).",
                       amount, ('store_credit', 'original_payment'))


# Cancellation and modification (POL-CAN-03). Stages: Order Placed -> Packed -> In Transit -> Out for Delivery.

DISPATCHED = ('In Transit', 'Out for Delivery')
# Orders not delivered, cancelled or refunded yet. A lost parcel counts: the customer is still waiting for it.
OPEN_STATUSES = ('Order Placed', 'Packed', 'In Transit', 'Out for Delivery', 'Lost in transit')


def _refuse_at_doorstep(order):
    if order.get('payment_mode') == 'COD':
        after = ('Refusing a cash-on-delivery parcel costs nothing, but 2 or more refused COD deliveries within '
                 '90 days disable cash on delivery for 90 days.')
    else:
        after = ('Once it is back at our Mumbai warehouse, the refund goes to your original payment method within '
                 '5–7 business days.')
    return ("You can refuse the parcel at the doorstep: don't open the carton or share the delivery OTP, and the "
            f'courier returns it to us. {after}')


def cancellation_eligibility(order):
    """Only orders still in Order Placed can be cancelled; the policy decides by warehouse status, not time."""
    oid, status = order['id'], order.get('status')
    if status == 'Cancelled':
        return Eligibility('ineligible', 'already_cancelled', f'Order {oid} is already cancelled.')
    if order.get('refunded'):
        return Eligibility('ineligible', 'already_refunded', f'Order {oid} has already been refunded.')
    if status == 'Order Placed':
        if order.get('payment_mode') == 'COD':
            return Eligibility('eligible', 'pre_dispatch_cancel',
                               'It was a cash-on-delivery order, so there is nothing to refund.', 0.0)
        amount = order['amount']
        return Eligibility('eligible', 'pre_dispatch_cancel',
                           f'{rupees(amount)} will be refunded to your original payment method. Refunds start within '
                           f"24 business hours of cancellation and then take {refund_timeline(order.get('payment_mode'))}.",
                           amount)
    if status == 'Packed':
        return Eligibility('ineligible', 'locked_for_dispatch',
                           f"Order {oid} is already packed with a shipping label, so it is locked for dispatch and can't "
                           f'be cancelled. {_refuse_at_doorstep(order)} You can also return it unopened within 7 days '
                           'of delivery.')
    if status in DISPATCHED:
        return Eligibility('ineligible', 'dispatched',
                           f"Order {oid} is already {status.lower()}, so it can't be cancelled in our system. "
                           f'{_refuse_at_doorstep(order)}')
    if status == 'Delivered':
        return Eligibility('ineligible', 'delivered',
                           f"Order {oid} has already been delivered, so it can't be cancelled. You can return it "
                           'unopened within 7 days of delivery; just ask me to start a return.')
    if status == 'Lost in transit':
        return Eligibility('escalate', 'lost_parcel', f'Order {oid} is marked lost in transit.')
    return Eligibility('ineligible', 'not_cancellable', f"Order {oid} can't be cancelled ({status}). {SUPPORT_CONTACT}")


CHANGE_LABELS = {'address': 'delivery address', 'pincode': 'pin code', 'phone': 'phone number'}
_PRE_DISPATCH_FIELDS = {'address': 'address', 'pincode': 'pin_code', 'phone': 'customer_phone'}


def modification_eligibility(order, change):
    """change is one of address (same pin code), pincode, phone, product or payment (POL-CAN-03 Tables 1–2)."""
    oid, status = order['id'], order.get('status')
    if change == 'product':
        alternative = ('While it is in Order Placed status you can cancel it free of charge and place a new order.'
                       if status == 'Order Placed' else
                       'You can refuse the parcel at the doorstep or return it unopened within 7 days of delivery.')
        return Eligibility('ineligible', 'product_change',
                           f"Products can't be added, removed or swapped after checkout. {alternative}")
    if change == 'payment':
        alternative = ('You can cancel it free of charge before dispatch and reorder with the payment method you want.'
                       if status == 'Order Placed' else
                       "Switching to cash on delivery isn't possible after dispatch. For a COD order you can pay by UPI "
                       'at the doorstep, but the ₹59 COD handling fee still applies.')
        return Eligibility('ineligible', 'payment_change', f"The payment method can't be changed directly. {alternative}")
    if order.get('refunded') or status in ('Delivered', 'Cancelled', 'Lost in transit', 'Refund approved'):
        return Eligibility('ineligible', 'not_modifiable',
                           f"Order {oid} is {status.lower()}, so its delivery details can't be changed.")
    if status == 'Order Placed':
        return Eligibility('eligible', f'update_{change}', f'The {CHANGE_LABELS[change]} can be updated before dispatch.',
                           field=_PRE_DISPATCH_FIELDS[change])
    if status in ('Packed', 'In Transit'):
        if change == 'phone':
            return Eligibility('eligible', 'add_alternate_phone',
                               'We can add an alternate contact number with the courier; it syncs within 24 hours.',
                               field='alternate_phone')
        if change == 'address':
            return Eligibility('escalate', 'address_update',
                               'After the shipping label is printed, address fixes are a best-effort request to the courier.')
        return Eligibility('ineligible', 'pincode_locked',
                           f"The pin code or city can't be changed once order {oid} is packed, because the courier "
                           'route is fixed. You can refuse the delivery and place a new order to the new address.')
    if status == 'Out for Delivery':
        return Eligibility('ineligible', 'out_for_delivery',
                           f"Order {oid} is already out for delivery, so its address and phone number can't be changed.")
    return Eligibility('ineligible', 'not_modifiable', f"Order {oid} can't be changed ({status}). {SUPPORT_CONTACT}")


def orders_for_request(orders, action, now=None):
    """The orders a signed-in customer's request without an order ID can mean, from their recent orders.

    A status question means the orders still in progress, or the newest order when none is. A cancellation or a
    delivery-detail change only matches orders whose status allows it; an address fix after dispatch counts, as
    it becomes a courier request. A return ('return', which needs now) matches orders delivered within
    RETURN_LOOKUP_WINDOW that aren't refunded. orders come from db.customer_orders (in-progress first, then newest
    first)."""
    action = action or 'status'
    if action == 'return':
        return [o for o in orders if o.get('status') == 'Delivered' and not o.get('refunded') and o.get('delivered_at')
                and now - o['delivered_at'] <= RETURN_LOOKUP_WINDOW]
    if action == 'cancel':
        return [o for o in orders if cancellation_eligibility(o).status == 'eligible']
    if action.startswith('modify_'):
        change = action.removeprefix('modify_')
        return [o for o in orders if modification_eligibility(o, change).status in ('eligible', 'escalate')]
    in_progress = [o for o in orders if o.get('status') in OPEN_STATUSES and not o.get('refunded')]
    return in_progress or orders[:1]


# Order IDs as customers write them: BO-100004, bo 100004 or BO100004, also with a zero for the O (B0-100004) or a
# dash other than the plain hyphen (from copy-paste or smart punctuation). Group 1 is the six digits. The router reads
# order IDs with it, and it keeps order IDs out of memory notes and out of the text searched for a phone number or pin
# code. PHONE_PATTERN also keeps phone numbers out of memory notes.
ORDER_ID_PATTERN = re.compile(r'\bB[O0][\s\-\u2010-\u2015]?(\d{6})\b', re.I)
PHONE_PATTERN = re.compile(r'(?<!\d)(?:\+?91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5}(?!\d)')
_PINCODE = re.compile(r'(?<!\d)[1-9]\d{2}\s?\d{3}(?!\d)')


def extract_new_value(change, text):
    """Find a new phone number or pin code in a message; for an address, the whole message. None if absent.
    Order IDs are removed first so BO-100001 is never read as a pin code. normalise_new_value still validates."""
    text = (text or '').strip()
    if change == 'address':
        return text or None
    pattern = {'phone': PHONE_PATTERN, 'pincode': _PINCODE}.get(change)
    match = pattern.search(ORDER_ID_PATTERN.sub(' ', text)) if pattern else None
    return match.group(0) if match else None


def normalise_new_value(change, value):
    """Validate a new phone, pin code or address from the customer. None means ask again."""
    text = (value or '').strip()
    if change == 'phone':
        digits = re.sub(r'\D', '', text)
        if len(digits) == 12 and digits.startswith('91'):
            digits = digits[2:]
        elif len(digits) == 11 and digits.startswith('0'):
            digits = digits[1:]
        return digits if re.fullmatch(r'[6-9]\d{9}', digits) else None
    if change == 'pincode':
        digits = re.sub(r'\s', '', text)
        return digits if re.fullmatch(r'[1-9]\d{5}', digits) else None
    if change == 'address':
        return text if 5 <= len(text) <= 300 else None
    return None
