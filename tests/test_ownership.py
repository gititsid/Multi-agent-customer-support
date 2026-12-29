"""Ownership check and read-only guests: a signed-in customer only reaches their own orders, and a guest can only
check an order's status by its ID (order IDs are sequential, so they are easy to guess)."""
import pytest

from app.agents.nodes import orders, returns
from app.agents.router import RouterDecision
from app.db import connect, escalations, get_order
from tests.demo_data import AARAV, owner_of


def action_requests():
    with connect() as c:
        return c.execute('SELECT * FROM action_requests').fetchall()


def order_events(thread='thread-1', kind='order_agent'):
    with connect() as c:
        return [r['detail'] for r in c.execute('SELECT detail FROM events WHERE thread_id=%s AND kind=%s '
                                               'ORDER BY created_at', (thread, kind))]


# Guests are read-only

@pytest.mark.parametrize('decision,question', [
    (RouterDecision(intent='order', order_id='BO-100001', order_action='cancel'), 'Cancel BO-100001'),
    (RouterDecision(intent='order', order_id='BO-100001', order_action='modify_phone', new_value='9820011223'),
     'Change the phone on BO-100001 to 9820011223'),
    (RouterDecision(intent='order', order_action='modify_address'), 'I want to change my address'),
], ids=['cancel', 'change', 'change without an order ID'])
def test_a_guest_must_sign_in_to_cancel_or_change_an_order(ask, fakes, decision, question):
    fakes.llm.structured(RouterDecision, decision)
    state = ask(question)
    assert state.values['answer'] == orders.SIGN_IN
    assert not state.interrupts and state.values['awaiting'] is None and action_requests() == []
    assert get_order('BO-100001')['status'] == 'Order Placed'
    [detail] = order_events()
    assert (detail['lookup'], detail['signed_in']) == ('sign_in_required', False)


def test_a_guest_must_sign_in_to_return_an_order(ask, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='returns', order_id='BO-100007',
                                                        return_reason='change_of_mind', opened=False))
    state = ask('Return BO-100007, it is sealed')
    assert state.values['answer'] == returns.SIGN_IN
    assert not state.interrupts and action_requests() == [] and get_order('BO-100007')['refunded'] is False
    assert order_events(kind='returns_agent')[0]['status'] == 'sign_in_required'


@pytest.mark.parametrize('order_id', ['BO-100006', None], ids=['with an order ID', 'without one'])
def test_a_guest_skin_reaction_still_reaches_the_safety_specialist(ask, fakes, order_id):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='returns', order_id=order_id,
                                                        return_reason='skin_reaction', opened=True))
    state = ask(f"return {order_id or 'the lotion'}, it gave me a rash")
    [ticket] = escalations()
    assert (ticket['reason'], ticket['priority'], ticket['order_id']) == ('safety', 'P1', order_id)
    assert 'stop using the product' in state.values['answer'] and not state.interrupts


def test_a_guest_can_still_check_a_status_by_order_id(ask, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='order', order_id='BO-100004', order_action='status'))
    assert ask('where is BO-100004?').values['answer'].startswith('Order BO-100004')
    assert (order_events()[0]['lookup'], order_events()[0]['found']) == ('order_id', True)


def test_a_guest_without_an_order_id_is_asked_for_it_and_told_about_sign_in(ask, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='order', order_action='status'))
    state = ask('where is my order?')
    assert state.values['answer'] == orders.ASK_ORDER_ID + orders.GUEST_HINT
    assert state.values['awaiting'] == {'action': 'status', 'need': 'order_id', 'order_id': None}


# Signed-in customers only reach their own orders

def _reply_for(ask, fakes, decision, question, thread):
    fakes.llm.structured(RouterDecision, decision)
    return ask(question, thread=thread, customer=AARAV)


@pytest.mark.parametrize('action', ['status', 'cancel', 'modify_phone'])
def test_another_customers_order_looks_like_a_wrong_id(ask, fakes, action):
    assert owner_of('BO-100004') != AARAV
    theirs = _reply_for(ask, fakes, RouterDecision(intent='order', order_id='BO-100004', order_action=action,
                                                   new_value='9820011223'), 'about BO-100004', 'thread-1')
    wrong = _reply_for(ask, fakes, RouterDecision(intent='order', order_id='BO-999999', order_action=action,
                                                  new_value='9820011223'), 'about BO-999999', 'thread-2')
    assert theirs.values['answer'] == wrong.values['answer'].replace('BO-999999', 'BO-100004')
    assert theirs.values['answer'].startswith('I could not find order BO-100004 on your account.')
    assert 'In Transit' not in theirs.values['answer'] and not theirs.interrupts and action_requests() == []
    # The bad ID is cleared, so it doesn't carry over to the next message.
    assert theirs.values['order_id'] == '' and theirs.values['awaiting']['need'] == 'order_id'


def test_another_customers_order_cannot_be_returned(ask, fakes):
    assert owner_of('BO-100006') != AARAV
    theirs = _reply_for(ask, fakes, RouterDecision(intent='returns', order_id='BO-100006', return_reason='damaged',
                                                   opened=True), 'BO-100006 arrived leaking', 'thread-1')
    wrong = _reply_for(ask, fakes, RouterDecision(intent='returns', order_id='BO-999999', return_reason='damaged',
                                                  opened=True), 'BO-999999 arrived leaking', 'thread-2')
    assert theirs.values['answer'] == wrong.values['answer'].replace('BO-999999', 'BO-100006')
    assert 'could not find order BO-100006 on your account' in theirs.values['answer']
    assert not theirs.interrupts and action_requests() == [] and theirs.values['order_id'] == ''


def test_the_owner_can_act_on_their_own_order(ask, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='order', order_id='BO-100001', order_action='cancel'))
    state = ask('Cancel BO-100001', customer=AARAV)
    assert state.interrupts[0].value['order_id'] == 'BO-100001'
    assert (order_events()[0]['lookup'], order_events()[0]['signed_in']) == ('order_id', True)