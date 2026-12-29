from app.agents.router import RouterDecision
from app.db import connect, escalations, get_order
from tests.demo_data import AARAV, owner_of


def order_request(order_id, action, new_value=None):
    return RouterDecision(intent='order', order_id=order_id, order_action=action, new_value=new_value)


def action_requests():
    with connect() as c:
        return c.execute('SELECT * FROM action_requests ORDER BY created_at').fetchall()


def test_cancelling_a_placed_prepaid_order_needs_approval_then_refunds(ask, decide, fakes):
    fakes.llm.structured(RouterDecision, order_request('BO-100001', 'cancel'))
    state = ask('Please cancel BO-100001', customer=owner_of('BO-100001'))
    [pending] = state.interrupts
    assert (pending.value['type'], pending.value['amount']) == ('cancel', 299.0)
    assert get_order('BO-100001')['status'] == 'Order Placed'

    state = decide(True)
    order = get_order('BO-100001')
    assert (order['status'], order['refunded']) == ('Cancelled', True)
    assert 'cancelled' in state.values['answer'] and '₹299.00 will be refunded' in state.values['answer']


def test_cancelling_a_cod_order_refunds_nothing(ask, decide, fakes):
    fakes.llm.structured(RouterDecision, order_request('BO-100002', 'cancel'))
    assert ask('cancel BO-100002', customer=owner_of('BO-100002')).interrupts[0].value['amount'] == 0.0
    decide(True)
    order = get_order('BO-100002')
    assert (order['status'], order['refunded']) == ('Cancelled', False)


def test_dispatched_orders_cannot_be_cancelled(ask, fakes):
    fakes.llm.structured(RouterDecision, order_request('BO-100004', 'cancel'))
    state = ask('cancel BO-100004', customer=owner_of('BO-100004'))
    assert not state.interrupts and action_requests() == []
    assert 'refuse the parcel at the doorstep' in state.values['answer']
    assert get_order('BO-100004')['status'] == 'In Transit'


def test_cancel_is_rechecked_if_the_order_moved_on_before_approval(ask, decide, fakes):
    fakes.llm.structured(RouterDecision, order_request('BO-100001', 'cancel'))
    ask('cancel BO-100001', customer=owner_of('BO-100001'))
    with connect() as c:
        c.execute("UPDATE orders SET status='Packed' WHERE id='BO-100001'")
    state = decide(True)
    assert get_order('BO-100001')['status'] == 'Packed'
    assert action_requests()[0]['decision'] == 'no_longer_eligible'
    assert 'locked for dispatch' in state.values['answer']


def test_phone_change_before_dispatch_updates_the_order(ask, decide, fakes):
    fakes.llm.structured(RouterDecision, order_request('BO-100001', 'modify_phone', '+91 98200 11223'))
    state = ask('change the phone on BO-100001 to +91 98200 11223', customer=owner_of('BO-100001'))
    assert state.interrupts[0].value['type'] == 'modify'
    assert '9820011223' in state.interrupts[0].value['summary']
    state = decide(True)
    assert get_order('BO-100001')['customer_phone'] == '9820011223'
    assert 'phone number for order BO-100001 is now 9820011223' in state.values['answer']


def test_phone_change_after_dispatch_adds_an_alternate_number(ask, decide, fakes):
    fakes.llm.structured(RouterDecision, order_request('BO-100004', 'modify_phone', '9820011223'))
    ask('add 9820011223 for BO-100004', customer=owner_of('BO-100004'))
    decide(True)
    order = get_order('BO-100004')
    assert (order['alternate_phone'], order['customer_phone']) == ('9820011223', '9930011223')


def test_address_change_before_dispatch_updates_the_order(ask, decide, fakes):
    fakes.llm.structured(RouterDecision, order_request('BO-100001', 'modify_address', 'Flat 14, Sea View Apartments, Bandra West'))
    ask('fix my flat number on BO-100001: Flat 14, Sea View Apartments, Bandra West', customer=owner_of('BO-100001'))
    decide(True)
    assert get_order('BO-100001')['address'] == 'Flat 14, Sea View Apartments, Bandra West'


def test_rejected_change_leaves_the_order_unchanged(ask, decide, fakes):
    fakes.llm.structured(RouterDecision, order_request('BO-100001', 'modify_phone', '9820011223'))
    ask('change phone on BO-100001 to 9820011223', customer=owner_of('BO-100001'))
    decide(False)
    assert get_order('BO-100001')['customer_phone'] == '9876543210'


def test_address_fix_after_dispatch_becomes_a_courier_ticket(ask, fakes):
    fakes.llm.structured(RouterDecision, order_request('BO-100004', 'modify_address', 'Flat 8, Shanti Niketan Society'))
    state = ask('BO-100004 has the wrong flat number, it should be Flat 8, Shanti Niketan Society',
                customer=owner_of('BO-100004'))
    assert not state.interrupts and action_requests() == []
    [ticket] = escalations()
    assert (ticket['reason'], ticket['order_id']) == ('address_update', 'BO-100004')
    assert 'Flat 8, Shanti Niketan Society' in ticket['summary']
    assert ticket['ticket'] in state.values['answer']


def test_missing_or_invalid_new_value_is_asked_for_again(ask, fakes):
    # The reply answers the awaited question, so the value comes from the message, not the LLM.
    fakes.llm.structured(RouterDecision, order_request('BO-100001', 'modify_phone'),
                         RouterDecision(intent='order', answers_last_question=True))
    assert 'new phone number' in ask('I need to change the phone number on BO-100001', customer=AARAV).values['answer']
    state = ask('12345', customer=AARAV)
    assert not state.interrupts and '10-digit' in state.values['answer']


def test_product_swaps_are_explained_not_requested(ask, fakes):
    fakes.llm.structured(RouterDecision, order_request('BO-100001', 'modify_product'))
    state = ask('swap the shampoo in BO-100001 for conditioner', customer=owner_of('BO-100001'))
    assert not state.interrupts and 'cancel it free of charge and place a new order' in state.values['answer']


def test_status_reply_is_a_template(ask, fakes):
    from datetime import datetime, timezone
    from app.domain.tracking import tracking_reply
    fakes.llm.structured(RouterDecision, order_request('BO-100004', 'status'))
    answer = ask('where is BO-100004').values['answer']
    assert answer == tracking_reply(get_order('BO-100004'), datetime.now(timezone.utc), detailed=False)
    assert answer.startswith('Order BO-100004\nStatus: In Transit\n')


# What the order agent is waiting for (state['awaiting'])

def test_asking_for_a_new_value_records_what_is_awaited(ask, fakes):
    fakes.llm.structured(RouterDecision, order_request('BO-100001', 'modify_phone'))
    state = ask('I need to change the phone number on BO-100001', customer=AARAV)
    assert state.values['awaiting'] == {'action': 'modify_phone', 'need': 'value', 'order_id': 'BO-100001'}


def test_asking_for_an_order_id_records_what_is_awaited(ask, fakes):
    fakes.llm.structured(RouterDecision, order_request(None, 'status'))
    state = ask('Where is my order?')  # a guest: there is no account to look in
    assert 'order ID' in state.values['answer']
    assert state.values['awaiting'] == {'action': 'status', 'need': 'order_id', 'order_id': None}


def test_a_signed_in_pin_code_change_uses_the_only_order_that_allows_it(ask, fakes):
    # BO-100014 is in transit, so its pin code is locked; the delivered orders can't change either.
    fakes.llm.structured(RouterDecision, order_request(None, 'modify_pincode'))
    state = ask('I want to change my pin code', customer=AARAV)
    assert state.values['answer'] == 'What is the new 6-digit pin code?'
    assert state.values['awaiting'] == {'action': 'modify_pincode', 'need': 'value', 'order_id': 'BO-100001'}
    assert state.values['order_id'] == 'BO-100001'


def test_an_unknown_order_id_is_asked_for_again(ask, fakes):
    fakes.llm.structured(RouterDecision, order_request('BO-999999', 'cancel'))
    state = ask('cancel BO-999999', customer=AARAV)
    assert 'could not find order BO-999999' in state.values['answer']
    assert state.values['awaiting']['need'] == 'order_id'


def test_nothing_is_awaited_after_a_valid_change_or_a_status_reply(ask, fakes):
    fakes.llm.structured(RouterDecision, order_request('BO-100001', 'modify_phone', '9820011223'))
    assert ask('change phone on BO-100001 to 9820011223', customer=AARAV).values['awaiting'] is None
    fakes.llm.structured(RouterDecision, order_request('BO-100004', 'status'))
    assert ask('where is BO-100004', thread='thread-2').values['awaiting'] is None