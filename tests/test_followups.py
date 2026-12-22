"""Two-step order changes: order_agent asks for a detail and the next message gives it (state['awaiting'])."""
import pytest

from app.agents import router as router_module
from app.agents.nodes.orders import ASK_FOR, INVALID
from app.agents.router import RouterDecision
from app.config import settings
from app.db import connect, get_order
from tests.test_router_decision import _ans


def router_events(thread='thread-1'):
    with connect() as c:
        return [r['detail'] for r in c.execute(
            "SELECT detail FROM events WHERE thread_id=%s AND kind='router' ORDER BY created_at", (thread,))]


@pytest.fixture
def decisions(monkeypatch):
    """decision_only router with scripted Decisions answers, one per turn. Records the questions sent."""
    monkeypatch.setattr(settings, 'router_provider', 'decision_only')
    queue, sent = [], []

    def fake(text, questions):
        sent.append(questions)
        return queue.pop(0)
    monkeypatch.setattr(router_module, 'decide', fake)

    def script(*answers):
        queue.extend(answers)
        return sent
    return script


# decision_only: no LLM call on any turn

def test_phone_change_over_three_turns_without_the_llm(ask, decide, fakes, decisions):
    decisions(_ans(intent='order', order_action='modify_phone'), _ans(reply=0.95), _ans(reply=0.9))

    state = ask('I want to change my phone number')
    assert 'order ID' in state.values['answer'] and state.values['awaiting']['need'] == 'order_id'
    state = ask('BO-100001')
    assert state.values['answer'] == ASK_FOR['phone']
    assert state.values['awaiting'] == {'action': 'modify_phone', 'need': 'value', 'order_id': 'BO-100001'}
    state = ask('98200 11223')
    assert state.interrupts[0].value['type'] == 'modify' and '9820011223' in state.interrupts[0].value['summary']

    decide(True)
    assert get_order('BO-100001')['customer_phone'] == '9820011223'
    assert not fakes.llm.calls
    assert [e['classifier'] for e in router_events()] == ['decision'] * 3
    assert [e['answers_last_question'] for e in router_events()] == [False, True, True]


def test_an_invalid_value_is_asked_for_again_until_a_valid_one_arrives(ask, fakes, decisions):
    decisions(_ans(intent='order', order_action='modify_phone'), _ans(reply=0.8), _ans(reply=0.9))
    ask('I need to change the phone number on BO-100001')
    state = ask('12345')
    assert state.values['answer'] == INVALID['phone'] and not state.interrupts
    assert state.values['awaiting'] == {'action': 'modify_phone', 'need': 'value', 'order_id': 'BO-100001'}
    assert ask('9820011223').interrupts[0].value['type'] == 'modify'
    assert not fakes.llm.calls


def test_address_change_over_two_turns(ask, decide, fakes, decisions):
    decisions(_ans(intent='order', order_action='modify_address'), _ans(reply=0.9))
    assert ask('I want to change my address on BO-100001').values['answer'] == ASK_FOR['address']
    ask('Flat 14, Sea View Apartments, Bandra West')
    decide(True)
    assert get_order('BO-100001')['address'] == 'Flat 14, Sea View Apartments, Bandra West'
    assert not fakes.llm.calls


def test_a_new_request_while_awaiting_an_address_is_answered_and_clears_it(ask, fakes, decisions):
    sent = decisions(_ans(intent='order', order_action='modify_address'),
                     _ans(intent='order', order_action='status', reply=0.1))
    ask('I want to change my address on BO-100001')
    state = ask('where is my order?')
    assert state.values['answer'].startswith('Order BO-100001 status: Order Placed')
    assert state.values['awaiting'] is None
    assert 'reply_to_prompt' in sent[1] and 'the corrected delivery address' in sent[1]['reply_to_prompt']['instructions']


# llm: the same rule with the LLM router

def test_llm_router_continues_an_awaited_change_with_the_value_from_the_message(ask, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='order', order_id='BO-100001', order_action='modify_phone'),
                         RouterDecision(intent='order', answers_last_question=True))
    ask('I need to change the phone number on BO-100001')
    state = ask('it is 98200 11223')
    assert '9820011223' in state.interrupts[0].value['summary']
    second = fakes.llm.calls_for(RouterDecision)[1].user
    assert 'The assistant is waiting for: the new phone number for order BO-100001.' in second


def test_llm_router_topic_switch_clears_what_is_awaited(ask, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='order', order_id='BO-100001', order_action='modify_address'),
                         RouterDecision(intent='policy', topic='returns', answers_last_question=False))
    ask('I want to change my address on BO-100001')
    state = ask('actually, what is the return window?')
    assert state.values['intent'] == 'policy' and state.values['awaiting'] is None
    assert not state.interrupts
