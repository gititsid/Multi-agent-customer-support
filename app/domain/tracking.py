"""Order tracking replies and order lists as plain text, built from the order rows alone (no I/O and no LLM call).

Dates are shown in India time. The signed-in owner also sees the product, courier and tracking number. A guest,
who may have guessed the sequential order ID, sees only the status, the stage line and the delivery date.
"""
from datetime import timedelta, timezone
from app.domain.rules import CHANGE_LABELS

# India has one time zone and no daylight saving time, so a fixed offset is exact and needs no tz database.
IST = timezone(timedelta(hours=5, minutes=30), 'IST')
STAGES = ('Placed', 'Packed', 'In Transit', 'Out for Delivery', 'Delivered')
# The stage each status is at. A refund is approved after delivery, so that parcel finished every stage.
_STAGE = {'Order Placed': 0, 'Packed': 1, 'In Transit': 2, 'Out for Delivery': 3, 'Delivered': 4,
          'Refund approved': 4}
LOST_LINE = '✓ Placed → ✓ Packed → ✗ Lost in transit'
LOST_NOTE = 'The courier has reported this parcel lost. Ask me to raise a ticket and our logistics desk will follow up.'
GUEST_HINT = 'Sign in to see the product, courier and tracking number.'
NO_ORDERS = "I can't find any orders on your account yet."


def invalid_order_id_reply(text):
    """For text written like an order ID that isn't one, such as "BO-10007" (one digit missing)."""
    return (f'"{text}" isn\'t a valid order ID. Order IDs look like BO-100004: BO followed by 6 digits. '
            'Please check it and send it again.')


def progress_line(status):
    """The stage line, e.g. '✓ Placed → ✓ Packed → ● In Transit → ○ Out for Delivery → ○ Delivered'
    (done, current, to come). None for a cancelled order or a status that is not a delivery stage."""
    if status == 'Lost in transit':
        return LOST_LINE
    if status not in _STAGE:
        return None
    current = _STAGE[status]
    finished = current == len(STAGES) - 1

    def mark(i):
        if i < current or finished:
            return '✓'
        return '●' if i == current else '○'
    return ' → '.join(f'{mark(i)} {name}' for i, name in enumerate(STAGES))


def _day(ts):
    return ts.astimezone(IST).date()


def show_date(ts, now):
    """A day in India time like 'Thu, 14 May', or 'today'. The year is added only when it is not this year."""
    day, today = _day(ts), _day(now)
    if day == today:
        return 'today'
    text = f'{day:%a}, {day.day} {day:%b}'
    return text if day.year == today.year else f'{text} {day.year}'


def _expected(order, now):
    """'today', 'Thu, 14 May' or 'Tue, 12 May (running late)' for an order still on its way, else None."""
    expected = order.get('expected_delivery_at')
    if not expected or order.get('delivered_at') or order.get('status') in ('Lost in transit', 'Cancelled'):
        return None
    late = ' (running late)' if _day(expected) < _day(now) else ''
    return show_date(expected, now) + late


def _delivered(order, now):
    """'today' or 'on Thu, 24 Dec': when the order was delivered."""
    when = show_date(order['delivered_at'], now)
    return 'today' if when == 'today' else f'on {when}'


def _delivery_line(order, now):
    if order.get('status') == 'Lost in transit':
        return LOST_NOTE
    if order.get('delivered_at'):
        return f'Delivered {_delivered(order, now)}'
    expected = _expected(order, now)
    return f'Expected delivery: {expected}' if expected else None


def _row_status(order, now):
    """A list row's status: 'In Transit, expected Thu, 31 Dec', 'Delivered on Thu, 24 Dec', 'Cancelled' and so on."""
    status = order.get('status') or 'Unknown'
    expected = _expected(order, now)
    if expected:
        return f'{status}, expected {expected}'
    if order.get('delivered_at') and status == 'Delivered':
        return f'Delivered {_delivered(order, now)}'
    if order.get('delivered_at') and status == 'Refund approved':
        return f'Refund approved, delivered {_delivered(order, now)}'
    return status


def _courier_line(order):
    if order.get('courier'):
        tracking = f" · Tracking number: {order['tracking_number']}" if order.get('tracking_number') else ''
        return f"Courier: {order['courier']}{tracking}"
    if order.get('status') == 'Order Placed':
        return 'Courier: assigned when the order is packed'
    return None


def tracking_reply(order, now, detailed):
    """The tracking reply for one order. detailed (the signed-in owner) adds the product, courier and tracking
    number; a guest gets a hint to sign in instead."""
    status = order.get('status') or 'Unknown'
    product = f" · {order['product']}" if detailed and order.get('product') else ''
    lines = [f"Order {order['id']}{product}", f'Status: {status}']
    if status == 'Cancelled':
        lines.append('This order was cancelled.' + (' Its refund has been approved.' if order.get('refunded') else ''))
    else:
        lines += [progress_line(status), _delivery_line(order, now)]
        if status == 'Refund approved':
            lines.append('A refund for this order has been approved.')
        if detailed:
            lines.append(_courier_line(order))
    if not detailed:
        lines.append(GUEST_HINT)
    return '\n'.join(line for line in lines if line)


def order_list_reply(orders, action, now):
    """A numbered list of the customer's orders, asking which one they mean. action is what the list is for: 'list'
    (their recent orders), 'status', 'cancel', 'return' or a change such as 'modify_phone'."""
    pick = 'Reply with the number or the order ID.'
    track = 'Reply with the number or the order ID for full tracking details.'
    if action == 'cancel':
        head, ask = 'Which order would you like to cancel?', pick
    elif action == 'return':
        head, ask = 'Which order would you like to return?', pick
    elif action.startswith('modify_'):
        what = CHANGE_LABELS.get(action.removeprefix('modify_'), 'details')
        head, ask = f'Which order should I change the {what} on?', pick
    elif action == 'list':
        head, ask = 'Your recent orders:', track
    else:
        head, ask = 'Your orders in progress:', track
    rows = [f"{n}. {o['id']} · {o['product']} · {_row_status(o, now)}" for n, o in enumerate(orders, 1)]
    return '\n'.join([head, *rows, ask])