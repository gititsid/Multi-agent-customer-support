from datetime import datetime, timedelta, timezone

import pytest

from app.domain.rules import return_eligibility

NOW = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)


def order(days_ago=5, **overrides):
    base = {'id': 'BO-100007', 'product': 'Smooth Finish Conditioner (150 ml)', 'status': 'Delivered',
            'delivered': True, 'delivered_at': NOW - timedelta(days=days_ago), 'refunded': False,
            'final_sale': False, 'amount': 299.0, 'payment_mode': 'UPI'}
    return {**base, **overrides}


NOT_DELIVERED = {'delivered': False, 'delivered_at': None}

RETURN_CASES = [
    # description, order, reason, opened, first order, status, code, refund amount
    ('sealed, 5 days', order(5), 'change_of_mind', False, False, 'eligible', 'standard_return', 299.0),
    ('opened, 5 days, repeat customer', order(5), 'change_of_mind', True, False, 'ineligible', 'opened', 0),
    ('sealed, 8 days', order(8), 'change_of_mind', False, False, 'ineligible', 'return_window_closed', 0),
    ('seal not stated', order(5), 'change_of_mind', None, False, 'needs_info', 'seal_status_needed', 0),
    ('final sale, change of mind', order(3, final_sale=True), 'change_of_mind', False, False, 'ineligible', 'final_sale', 0),
    ('final sale, first-order dislike', order(3, final_sale=True), 'first_order_dislike', True, True, 'ineligible', 'final_sale', 0),
    ('final sale, damaged within 48h', order(1, final_sale=True), 'damaged', True, False, 'eligible', 'transit_damage', 299.0),
    ('damaged after 3 days', order(3), 'damaged', None, False, 'ineligible', 'claim_window_closed', 0),
    ('wrong item after 1 day', order(1), 'wrong_item', None, False, 'eligible', 'wrong_item', 299.0),
    ('wrong item after 3 days', order(3), 'wrong_item', None, False, 'ineligible', 'claim_window_closed', 0),
    ('expired after 6 days', order(6), 'expired', True, False, 'eligible', 'expired', 299.0),
    ('expired after 8 days', order(8), 'expired', True, False, 'ineligible', 'claim_window_closed', 0),
    ('defect after 13 days', order(13), 'defect', True, False, 'eligible', 'manufacturing_defect', 299.0),
    ('defect after 15 days', order(15), 'defect', True, False, 'ineligible', 'claim_window_closed', 0),
    ('first order, disliked, capped at ₹349', order(10, amount=519.0), 'first_order_dislike', True, True,
     'eligible', 'first_order_guarantee', 349.0),
    ('first order, disliked, under the cap', order(10, amount=249.0), 'first_order_dislike', True, True,
     'eligible', 'first_order_guarantee', 249.0),
    ('first order, opened change of mind', order(5), 'change_of_mind', True, True, 'eligible', 'first_order_guarantee', 299.0),
    ('first order, disliked after 15 days', order(15), 'first_order_dislike', True, True, 'ineligible', 'guarantee_window_closed', 0),
    ('disliked, not the first order', order(10), 'first_order_dislike', True, False, 'ineligible', 'not_first_order', 0),
    ('disliked but still sealed', order(5), 'first_order_dislike', False, False, 'eligible', 'standard_return', 299.0),
    ('skin reaction', order(5), 'skin_reaction', True, False, 'escalate', 'skin_reaction', 0),
    ('not delivered yet', order(**NOT_DELIVERED, status='In Transit'), 'change_of_mind', False, False,
     'ineligible', 'not_delivered', 0),
    ('lost in transit', order(**NOT_DELIVERED, status='Lost in transit'), 'damaged', None, False, 'escalate', 'lost_parcel', 0),
    ('already refunded', order(5, refunded=True, status='Refund approved'), 'change_of_mind', False, False,
     'ineligible', 'already_refunded', 0),
    ('cancelled', order(**NOT_DELIVERED, status='Cancelled'), 'change_of_mind', False, False, 'ineligible', 'cancelled', 0),
    ('reason unknown', order(5), 'unknown', None, False, 'needs_info', 'reason_needed', 0),
    ('reason missing', order(5), None, None, False, 'needs_info', 'reason_needed', 0),
    ('delivered but no delivery date', order(delivered_at=None), 'change_of_mind', False, False,
     'escalate', 'delivery_date_unknown', 0),
]


@pytest.mark.parametrize('o,reason,opened,first,status,code,amount', [c[1:] for c in RETURN_CASES],
                         ids=[c[0] for c in RETURN_CASES])
def test_return_eligibility(o, reason, opened, first, status, code, amount):
    result = return_eligibility(o, reason, opened, NOW, first)
    assert (result.status, result.code, result.refund_amount) == (status, code, amount)
    assert result.message


def test_standard_return_offers_store_credit_or_original_payment_minus_pickup_fee():
    result = return_eligibility(order(5), 'change_of_mind', False, NOW, False)
    assert result.refund_options == ('store_credit', 'original_payment')
    assert '₹299.00' in result.message and '₹250.00' in result.message and '2–4 business days' in result.message


def test_first_order_guarantee_is_store_credit_only():
    result = return_eligibility(order(10, amount=519.0), 'first_order_dislike', True, NOW, True)
    assert result.refund_options == ('store_credit',) and '₹349.00' in result.message


def test_cod_refunds_go_through_a_payout_link():
    result = return_eligibility(order(5, payment_mode='COD'), 'change_of_mind', False, NOW, False)
    assert 'payout link' in result.message


@pytest.mark.parametrize('status,hint', [('Order Placed', 'cancel'), ('Packed', 'refuse'),
                                         ('In Transit', 'refuse'), ('Out for Delivery', 'refuse')])
def test_undelivered_orders_point_to_cancelling_or_refusing(status, hint):
    result = return_eligibility(order(**NOT_DELIVERED, status=status), 'change_of_mind', False, NOW, False)
    assert hint in result.message.lower()


def test_damage_window_is_48_hours_not_two_calendar_days():
    assert return_eligibility(order(days_ago=1.9), 'damaged', None, NOW, False).status == 'eligible'
    assert return_eligibility(order(days_ago=2.1), 'damaged', None, NOW, False).status == 'ineligible'


# Cancellation and modification (POL-CAN-03)

from app.domain.rules import cancellation_eligibility, modification_eligibility, normalise_new_value  # noqa: E402


def placed(status='Order Placed', **overrides):
    return order(**{'delivered': status == 'Delivered', 'delivered_at': None, 'status': status, **overrides})


CANCEL_CASES = [
    ('order placed, prepaid', placed(payment_mode='UPI'), 'eligible', 'pre_dispatch_cancel', 299.0),
    ('order placed, COD', placed(payment_mode='COD'), 'eligible', 'pre_dispatch_cancel', 0.0),
    ('packed', placed('Packed'), 'ineligible', 'locked_for_dispatch', 0),
    ('in transit', placed('In Transit'), 'ineligible', 'dispatched', 0),
    ('out for delivery', placed('Out for Delivery'), 'ineligible', 'dispatched', 0),
    ('delivered', placed('Delivered'), 'ineligible', 'delivered', 0),
    ('already cancelled', placed('Cancelled'), 'ineligible', 'already_cancelled', 0),
    ('refunded', placed('Refund approved', refunded=True), 'ineligible', 'already_refunded', 0),
    ('lost in transit', placed('Lost in transit'), 'escalate', 'lost_parcel', 0),
]


@pytest.mark.parametrize('o,status,code,amount', [c[1:] for c in CANCEL_CASES], ids=[c[0] for c in CANCEL_CASES])
def test_cancellation_eligibility(o, status, code, amount):
    result = cancellation_eligibility(o)
    assert (result.status, result.code, result.refund_amount) == (status, code, amount)
    assert result.message


def test_refusing_a_cod_parcel_warns_about_the_cod_limit():
    assert '90 days' in cancellation_eligibility(placed('In Transit', payment_mode='COD')).message
    assert '5–7 business days' in cancellation_eligibility(placed('In Transit', payment_mode='UPI')).message


MODIFY_CASES = [
    ('Order Placed', 'address', 'eligible', 'update_address', 'address'),
    ('Order Placed', 'pincode', 'eligible', 'update_pincode', 'pin_code'),
    ('Order Placed', 'phone', 'eligible', 'update_phone', 'customer_phone'),
    ('Order Placed', 'product', 'ineligible', 'product_change', None),
    ('Order Placed', 'payment', 'ineligible', 'payment_change', None),
    ('Packed', 'phone', 'eligible', 'add_alternate_phone', 'alternate_phone'),
    ('Packed', 'address', 'escalate', 'address_update', None),
    ('Packed', 'pincode', 'ineligible', 'pincode_locked', None),
    ('In Transit', 'phone', 'eligible', 'add_alternate_phone', 'alternate_phone'),
    ('In Transit', 'address', 'escalate', 'address_update', None),
    ('In Transit', 'pincode', 'ineligible', 'pincode_locked', None),
    ('In Transit', 'product', 'ineligible', 'product_change', None),
    ('In Transit', 'payment', 'ineligible', 'payment_change', None),
    ('Out for Delivery', 'address', 'ineligible', 'out_for_delivery', None),
    ('Out for Delivery', 'phone', 'ineligible', 'out_for_delivery', None),
    ('Delivered', 'address', 'ineligible', 'not_modifiable', None),
    ('Cancelled', 'phone', 'ineligible', 'not_modifiable', None),
]


@pytest.mark.parametrize('stage,change,status,code,field', MODIFY_CASES, ids=[f'{c[0]}-{c[1]}' for c in MODIFY_CASES])
def test_modification_eligibility(stage, change, status, code, field):
    result = modification_eligibility(placed(stage), change)
    assert (result.status, result.code, result.field) == (status, code, field)
    assert result.message


@pytest.mark.parametrize('change,value,expected', [
    ('phone', '+91 98765 01234', '9876501234'),
    ('phone', '098765-01234', '9876501234'),
    ('phone', '12345', None),
    ('phone', '1234567890', None),
    ('pincode', '400 050', '400050'),
    ('pincode', '000123', None),
    ('address', '  Flat 4, Palm Court, Bandra West, Mumbai  ', 'Flat 4, Palm Court, Bandra West, Mumbai'),
    ('address', '   ', None),
    ('address', 'x' * 301, None),
    ('phone', None, None),
])
def test_normalise_new_value(change, value, expected):
    assert normalise_new_value(change, value) == expected


from app.domain.rules import extract_new_value  # noqa: E402


@pytest.mark.parametrize('change,text,canonical', [
    ('phone', 'my new number is +91 98200 11223', '9820011223'),
    ('phone', 'change to 09820011223', '9820011223'),
    ('phone', '98200-11223', '9820011223'),
    ('phone', 'change the phone on BO-100001 to 9820011223', '9820011223'),
    ('phone', 'BO-100001', None),
    ('phone', '12345', None),
    ('pincode', 'pin 400 050', '400050'),
    ('pincode', 'new pin is 400050', '400050'),
    ('pincode', 'BO-100001 pin 400050', '400050'),
    ('pincode', 'BO-100001', None),
    ('pincode', 'please call 9820011223', None),
    ('pincode', 'no digits here', None),
    ('address', '  Flat 14, Sea View Apartments, Bandra West ', 'Flat 14, Sea View Apartments, Bandra West'),
    ('address', '   ', None),
    ('product', 'swap it for the conditioner', None),
    ('phone', None, None),
])
def test_extract_new_value(change, text, canonical):
    assert normalise_new_value(change, extract_new_value(change, text)) == canonical


def test_extract_new_value_returns_none_when_nothing_matches():
    assert extract_new_value('pincode', 'BO-100001') is None
    assert extract_new_value('phone', 'call me later') is None
    assert extract_new_value('address', '') is None