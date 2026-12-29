"""Tracking replies: the stage line and delivery date for everyone, plus the product, courier and tracking number
for the signed-in owner only."""
from datetime import datetime, timedelta, timezone

import pytest

from app.agents.router import RouterDecision
from app.domain.tracking import GUEST_HINT, LOST_NOTE, order_list_reply, progress_line, show_date, tracking_reply
from tests.demo_data import MEERA

NOW = datetime(2026, 5, 13, 6, 30, tzinfo=timezone.utc)  # noon on Wed 13 May in India
DELIVERED = ('Delivered', 'Refund approved')


def order(status, **fields):
    base = {'id': 'BO-100004', 'product': 'Refreshing Body Wash (250 ml)', 'status': status, 'courier': 'Blue Dart',
            'tracking_number': 'BD7845120369', 'refunded': False, 'expected_delivery_at': NOW + timedelta(days=1),
            'delivered_at': NOW - timedelta(days=5) if status in DELIVERED else None}
    return {**base, **fields}


@pytest.mark.parametrize('status,line', [
    ('Order Placed', '● Placed → ○ Packed → ○ In Transit → ○ Out for Delivery → ○ Delivered'),
    ('Packed', '✓ Placed → ● Packed → ○ In Transit → ○ Out for Delivery → ○ Delivered'),
    ('In Transit', '✓ Placed → ✓ Packed → ● In Transit → ○ Out for Delivery → ○ Delivered'),
    ('Out for Delivery', '✓ Placed → ✓ Packed → ✓ In Transit → ● Out for Delivery → ○ Delivered'),
    ('Delivered', '✓ Placed → ✓ Packed → ✓ In Transit → ✓ Out for Delivery → ✓ Delivered'),
    ('Refund approved', '✓ Placed → ✓ Packed → ✓ In Transit → ✓ Out for Delivery → ✓ Delivered'),
    ('Lost in transit', '✓ Placed → ✓ Packed → ✗ Lost in transit'),
    ('Cancelled', None),
    ('Something new', None),
])
def test_progress_line(status, line):
    assert progress_line(status) == line


def test_dates_are_shown_in_india_time():
    assert show_date(NOW, NOW) == 'today'
    assert show_date(NOW + timedelta(days=1), NOW) == 'Thu, 14 May'
    assert show_date(datetime(2026, 5, 13, 20, 0, tzinfo=timezone.utc), NOW) == 'Thu, 14 May'  # 01:30 IST on 14 May
    assert show_date(datetime(2026, 5, 8, 12, 0, tzinfo=timezone.utc), NOW) == 'Fri, 8 May'  # no zero padding
    assert show_date(datetime(2027, 1, 1, 12, 0, tzinfo=timezone.utc), NOW) == 'Fri, 1 Jan 2027'


def test_the_owner_sees_the_product_courier_and_tracking_number():
    assert tracking_reply(order('In Transit'), NOW, detailed=True) == (
        'Order BO-100004 · Refreshing Body Wash (250 ml)\n'
        'Status: In Transit\n'
        '✓ Placed → ✓ Packed → ● In Transit → ○ Out for Delivery → ○ Delivered\n'
        'Expected delivery: Thu, 14 May\n'
        'Courier: Blue Dart · Tracking number: BD7845120369')


def test_a_guest_sees_the_status_stages_and_date_only():
    assert tracking_reply(order('In Transit'), NOW, detailed=False) == (
        'Order BO-100004\n'
        'Status: In Transit\n'
        '✓ Placed → ✓ Packed → ● In Transit → ○ Out for Delivery → ○ Delivered\n'
        'Expected delivery: Thu, 14 May\n'
        'Sign in to see the product, courier and tracking number.')


@pytest.mark.parametrize('status', ['Order Placed', 'Packed', 'In Transit', 'Out for Delivery', 'Delivered',
                                    'Refund approved', 'Cancelled', 'Lost in transit'])
def test_a_guest_never_sees_the_product_courier_or_tracking_number(status):
    reply = tracking_reply(order(status), NOW, detailed=False)
    for private in ('Refreshing Body Wash', 'Blue Dart', 'BD7845120369', 'Courier'):
        assert private not in reply
    assert reply.startswith(f'Order BO-100004\nStatus: {status}') and reply.endswith(GUEST_HINT)


def test_an_order_not_packed_yet_has_no_courier_yet():
    placed = order('Order Placed', courier=None, tracking_number=None, expected_delivery_at=NOW + timedelta(days=3))
    assert tracking_reply(placed, NOW, detailed=True).splitlines()[2:] == [
        '● Placed → ○ Packed → ○ In Transit → ○ Out for Delivery → ○ Delivered',
        'Expected delivery: Sat, 16 May', 'Courier: assigned when the order is packed']


def test_out_for_delivery_today():
    reply = tracking_reply(order('Out for Delivery', expected_delivery_at=NOW + timedelta(hours=3)), NOW, True)
    assert 'Expected delivery: today' in reply.splitlines()


def test_a_late_order_says_it_is_running_late():
    late = order('In Transit', expected_delivery_at=NOW - timedelta(days=1))
    assert 'Expected delivery: Tue, 12 May (running late)' in tracking_reply(late, NOW, False).splitlines()


def test_a_delivered_order_shows_the_delivery_date():
    lines = tracking_reply(order('Delivered', expected_delivery_at=None), NOW, True).splitlines()
    assert lines[2:] == ['✓ Placed → ✓ Packed → ✓ In Transit → ✓ Out for Delivery → ✓ Delivered',
                         'Delivered on Fri, 8 May', 'Courier: Blue Dart · Tracking number: BD7845120369']
    today = order('Delivered', delivered_at=NOW - timedelta(hours=2))
    assert 'Delivered today' in tracking_reply(today, NOW, False).splitlines()


def test_a_refunded_order_says_so():
    lines = tracking_reply(order('Refund approved', refunded=True), NOW, False).splitlines()
    assert lines[3:5] == ['Delivered on Fri, 8 May', 'A refund for this order has been approved.']


def test_a_cancelled_order_has_no_stage_line_or_courier():
    assert tracking_reply(order('Cancelled', courier=None), NOW, True) == (
        'Order BO-100004 · Refreshing Body Wash (250 ml)\nStatus: Cancelled\nThis order was cancelled.')
    assert tracking_reply(order('Cancelled', refunded=True), NOW, True).endswith(
        'This order was cancelled. Its refund has been approved.')


def test_a_lost_parcel_offers_a_ticket_instead_of_a_date():
    lost = order('Lost in transit', expected_delivery_at=NOW - timedelta(days=5))
    lines = tracking_reply(lost, NOW, True).splitlines()
    assert lines[2:] == ['✓ Placed → ✓ Packed → ✗ Lost in transit', LOST_NOTE,
                         'Courier: Blue Dart · Tracking number: BD7845120369']


def test_order_lists_number_each_order_and_ask_which_one():
    two = [order('Order Placed', id='BO-100001', product='Daily Clean Shampoo (200 ml)', courier=None,
                 expected_delivery_at=NOW + timedelta(days=3)),
           order('In Transit', id='BO-100014', product='Daily Hydration Moisturizer (100 ml)')]
    assert order_list_reply(two, 'status', NOW) == (
        'Your orders in progress:\n'
        '1. BO-100001 · Daily Clean Shampoo (200 ml) · Order Placed, expected Sat, 16 May\n'
        '2. BO-100014 · Daily Hydration Moisturizer (100 ml) · In Transit, expected Thu, 14 May\n'
        'Reply with the number or the order ID for full tracking details.')
    cancel = order_list_reply(two, 'cancel', NOW).splitlines()
    assert (cancel[0], cancel[-1]) == ('Which order would you like to cancel?', 'Reply with the number or the order ID.')
    assert order_list_reply(two, 'modify_phone', NOW).startswith('Which order should I change the phone number on?\n')
    lost = order('Lost in transit', id='BO-100013', product='Kit', expected_delivery_at=NOW - timedelta(days=5))
    assert '1. BO-100013 · Kit · Lost in transit\n' in order_list_reply([lost], 'status', NOW)


# Through the graph

def test_the_owner_gets_the_full_tracking_reply(ask, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='order', order_id='BO-100004', order_action='status'))
    lines = ask('Where is BO-100004?', customer=MEERA).values['answer'].splitlines()
    assert lines[0] == 'Order BO-100004 · Refreshing Body Wash (250 ml)' and lines[1] == 'Status: In Transit'
    assert lines[3].startswith('Expected delivery: ') and lines[4] == 'Courier: Blue Dart · Tracking number: BD7845120369'
    assert len(fakes.llm.calls) == 1  # the router only: the reply is a template


def test_a_guest_gets_the_limited_tracking_reply(ask, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='order', order_id='BO-100004', order_action='status'))
    lines = ask('Where is BO-100004?').values['answer'].splitlines()
    assert lines[:3] == ['Order BO-100004', 'Status: In Transit',
                         '✓ Placed → ✓ Packed → ● In Transit → ○ Out for Delivery → ○ Delivered']
    assert lines[3].startswith('Expected delivery: ') and lines[4:] == [GUEST_HINT]


def test_list_rows_say_where_each_order_is():
    rows = [order('In Transit', id='BO-1', product='A'),
            order('Delivered', id='BO-2', product='B'),
            order('Refund approved', id='BO-3', product='C', refunded=True),
            order('Cancelled', id='BO-4', product='D'),
            order('Lost in transit', id='BO-5', product='E', expected_delivery_at=NOW - timedelta(days=5)),
            order('Out for Delivery', id='BO-6', product='F', expected_delivery_at=NOW - timedelta(days=1)),
            order('Delivered', id='BO-7', product='G', delivered_at=NOW - timedelta(hours=1))]
    assert order_list_reply(rows, 'list', NOW).splitlines() == [
        'Your recent orders:',
        '1. BO-1 · A · In Transit, expected Thu, 14 May',
        '2. BO-2 · B · Delivered on Fri, 8 May',
        '3. BO-3 · C · Refund approved, delivered on Fri, 8 May',
        '4. BO-4 · D · Cancelled',
        '5. BO-5 · E · Lost in transit',
        '6. BO-6 · F · Out for Delivery, expected Tue, 12 May (running late)',
        '7. BO-7 · G · Delivered today',
        'Reply with the number or the order ID for full tracking details.']
    returns = order_list_reply(rows[1:3], 'return', NOW).splitlines()
    assert (returns[0], returns[-1]) == ('Which order would you like to return?', 'Reply with the number or the order ID.')