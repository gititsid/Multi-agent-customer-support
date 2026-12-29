"""Order IDs as customers type them. A zero for the O or another kind of dash still reads as the order ID, and text
written like an order ID with the wrong number of digits is never answered with another order's details."""
import pytest

from app.agents.router import RouterDecision, find_order_ids
from app.db import connect
from app.domain.rules import extract_new_value
from app.domain.tracking import invalid_order_id_reply
from tests.demo_data import AARAV, ROHAN


def order_request(order_id=None, action='status', **fields):
    return RouterDecision(intent='order', order_id=order_id, order_action=action, **fields)


def router_events(thread='thread-1'):
    with connect() as c:
        return [r['detail'] for r in c.execute(
            "SELECT detail FROM events WHERE thread_id=%s AND kind='router' ORDER BY created_at", (thread,))]


@pytest.mark.parametrize('typed', ['BO-100007', 'bo-100007', 'B0-100007', 'b0100007', 'BO 100007', 'BO100007',
                                   'BO\u2013100007', 'BO\u2011100007', 'BO\u2014100007'],
                         ids=['plain', 'lower case', 'zero', 'zero, no dash', 'space', 'no dash', 'en dash',
                              'non-breaking hyphen', 'em dash'])
def test_order_ids_are_read_as_customers_type_them(typed):
    assert find_order_ids(f'where is {typed}?') == ['BO-100007']


@pytest.mark.parametrize('text', ['BO-1000071', 'BO-10007', 'XBO-100007', 'B2-100007', 'BO-100007X', 'order 100007'])
def test_text_that_is_not_an_order_id(text):
    assert find_order_ids(text) == []


def test_an_order_id_with_a_zero_is_not_read_as_a_pin_code():
    assert extract_new_value('pincode', 'B0-100001, new pin 400069') == '400069'
    assert extract_new_value('phone', 'B0\u2011100001 98200 11223') == '98200 11223'


def test_another_customers_order_typed_with_a_zero_is_not_found(ask, fakes):
    """Rohan's screenshot: "B0-100007" was not read as an order ID, so he got his own order again."""
    fakes.llm.structured(RouterDecision, order_request(), order_request())
    assert ask('Where is my order?', customer=ROHAN).values['answer'].startswith('Order BO-100003 · ')
    state = ask('where is B0-100007', customer=ROHAN)
    assert state.values['answer'].startswith('I could not find order BO-100007 on your account.')
    assert state.values['order_id'] == ''


@pytest.mark.parametrize('customer', [None, ROHAN], ids=['guest', 'signed in'])
def test_a_mistyped_order_id_is_never_answered_with_another_order(ask, fakes, customer):
    fakes.llm.structured(RouterDecision, order_request('BO-100003'), order_request())
    ask('Where is BO-100003?', customer=customer)
    state = ask('and where is BO-10007?', customer=customer)
    assert state.values['answer'] == invalid_order_id_reply('BO-10007')
    assert state.values['answer'].startswith('"BO-10007" isn\'t a valid order ID. Order IDs look like BO-100004')
    assert state.values['order_id'] == ''
    assert state.values['awaiting'] == {'action': 'status', 'need': 'order_id', 'order_id': None}
    assert router_events()[-1]['unreadable_order_id'] is True


def test_the_corrected_order_id_continues_the_request(ask, fakes):
    fakes.llm.structured(RouterDecision, order_request(action='cancel'),
                         RouterDecision(intent='order', answers_last_question=True))
    assert ask('cancel BO-10001', customer=AARAV).values['answer'] == invalid_order_id_reply('BO-10001')
    state = ask('sorry, BO-100001', customer=AARAV)
    assert (state.interrupts[0].value['type'], state.interrupts[0].value['order_id']) == ('cancel', 'BO-100001')


def test_a_mistyped_id_in_a_change_request_never_changes_the_last_order(ask, fakes):
    fakes.llm.structured(RouterDecision, order_request('BO-100014'),
                         order_request(action='modify_phone', new_value='9820011223'))
    ask('Where is BO-100014?', customer=AARAV)
    state = ask('Change the phone on BO-10001 to 9820011223', customer=AARAV)
    assert state.values['answer'] == invalid_order_id_reply('BO-10001') and not state.interrupts


def test_a_mistyped_id_in_a_return_request_is_not_guessed(ask, fakes):
    fakes.llm.structured(RouterDecision, order_request('BO-100007'),
                         RouterDecision(intent='returns', return_reason='change_of_mind', opened=False))
    ask('Where is BO-100007?', customer=AARAV)
    state = ask('I want to return BO-10009, it is sealed', customer=AARAV)
    assert state.values['answer'] == invalid_order_id_reply('BO-10009') and not state.interrupts


def test_a_new_address_the_agent_asked_for_is_not_read_as_an_order_id(ask, fakes):
    address = 'Flat BO-1203, Sea View Apartments, Bandra West'
    fakes.llm.structured(RouterDecision, order_request('BO-100001', 'modify_address'),
                         RouterDecision(intent='order', answers_last_question=True))
    ask('I want to change my address on BO-100001', customer=AARAV)
    state = ask(address, customer=AARAV)
    assert state.interrupts[0].value['summary'] == f'Change the delivery address on BO-100001 (Order Placed) to: {address}'


def test_order_id_like_text_inside_a_new_address_is_not_an_order_id(ask, fakes):
    address = 'Flat BO-1203, Sea View Apartments, Bandra West'
    fakes.llm.structured(RouterDecision, order_request(action='modify_address', new_value=address))
    answer = ask(f'Change my delivery address to {address}', customer=AARAV).values['answer']
    assert answer.startswith('Which order should I change the delivery address on?')


def test_order_id_like_text_outside_order_and_return_requests_is_ignored(ask, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='escalation', escalation_reason='safety'))
    state = ask('I got a rash, the batch number is B02231')
    assert state.values['unreadable_order_id'] is None and 'stop using the product' in state.values['answer']