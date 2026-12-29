"""Two-step order changes: order_agent asks for a detail and the next message gives it (state['awaiting'])."""
import pytest

from app.agents import router as router_module
from app.agents.nodes.escalation import OFFER_REPLY
from app.agents.nodes.orders import ASK_FOR, INVALID
from app.agents.router import RouterDecision
from app.config import settings
from app.db import connect, escalations, get_order
from tests.demo_data import AARAV
from tests.test_router_decision import _ans


def router_events(thread='thread-1'):
    with connect() as c:
        return [r['detail'] for r in c.execute(
            "SELECT detail FROM events WHERE thread_id=%s AND kind='router' ORDER BY created_at", (thread,))]


@pytest.fixture
def aarav(ask):
    """ask() signed in as Aarav, who owns BO-100001, BO-100007, BO-100009 and BO-100014."""
    return lambda question, **kwargs: ask(question, customer=AARAV, **kwargs)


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

def test_phone_change_over_three_turns_without_the_llm(aarav, decide, fakes, decisions):
    decisions(_ans(intent='order', order_action='modify_phone'), _ans(reply=0.95), _ans(reply=0.9))

    state = aarav('I want to change my phone number')
    assert 'order ID' in state.values['answer'] and state.values['awaiting']['need'] == 'order_id'
    state = aarav('BO-100001')
    assert state.values['answer'] == ASK_FOR['phone']
    assert state.values['awaiting'] == {'action': 'modify_phone', 'need': 'value', 'order_id': 'BO-100001'}
    state = aarav('98200 11223')
    assert state.interrupts[0].value['type'] == 'modify' and '9820011223' in state.interrupts[0].value['summary']

    decide(True)
    assert get_order('BO-100001')['customer_phone'] == '9820011223'
    assert not fakes.llm.calls
    assert [e['classifier'] for e in router_events()] == ['decision'] * 3
    assert [e['answers_last_question'] for e in router_events()] == [False, True, True]


def test_an_invalid_value_is_asked_for_again_until_a_valid_one_arrives(aarav, fakes, decisions):
    decisions(_ans(intent='order', order_action='modify_phone'), _ans(reply=0.8), _ans(reply=0.9))
    aarav('I need to change the phone number on BO-100001')
    state = aarav('12345')
    assert state.values['answer'] == INVALID['phone'] and not state.interrupts
    assert state.values['awaiting'] == {'action': 'modify_phone', 'need': 'value', 'order_id': 'BO-100001'}
    assert aarav('9820011223').interrupts[0].value['type'] == 'modify'
    assert not fakes.llm.calls


def test_address_change_over_two_turns(aarav, decide, fakes, decisions):
    decisions(_ans(intent='order', order_action='modify_address'), _ans(reply=0.9))
    assert aarav('I want to change my address on BO-100001').values['answer'] == ASK_FOR['address']
    aarav('Flat 14, Sea View Apartments, Bandra West')
    decide(True)
    assert get_order('BO-100001')['address'] == 'Flat 14, Sea View Apartments, Bandra West'
    assert not fakes.llm.calls


def test_a_new_request_while_awaiting_an_address_is_answered_and_clears_it(aarav, fakes, decisions):
    sent = decisions(_ans(intent='order', order_action='modify_address'),
                     _ans(intent='order', order_action='status', reply=0.1, same_order=0.9))
    aarav('I want to change my address on BO-100001')
    state = aarav('where is my order?')
    assert state.values['answer'].startswith('Order BO-100001 · Daily Clean Shampoo (200 ml)\nStatus: Order Placed')
    assert state.values['awaiting'] is None
    assert 'reply_to_prompt' in sent[1] and 'the corrected delivery address' in sent[1]['reply_to_prompt']['instructions']
    assert 'about order BO-100001' in sent[1]['same_order']['instructions']


# llm: the same rule with the LLM router

def test_llm_router_continues_an_awaited_change_with_the_value_from_the_message(aarav, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='order', order_id='BO-100001', order_action='modify_phone'),
                         RouterDecision(intent='order', answers_last_question=True))
    aarav('I need to change the phone number on BO-100001')
    state = aarav('it is 98200 11223')
    assert '9820011223' in state.interrupts[0].value['summary']
    second = fakes.llm.calls_for(RouterDecision)[1].user
    assert 'The assistant is waiting for: the new phone number for order BO-100001.' in second


def test_llm_router_topic_switch_clears_what_is_awaited(aarav, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='order', order_id='BO-100001', order_action='modify_address'),
                         RouterDecision(intent='policy', topic='returns', answers_last_question=False))
    aarav('I want to change my address on BO-100001')
    state = aarav('actually, what is the return window?')
    assert state.values['intent'] == 'policy' and state.values['awaiting'] is None
    assert not state.interrupts


# Disputes: disagreeing with a refusal opens a complaint ticket instead of repeating it

WRONG_ITEM = 'I got the wrong item in BO-100009'
DISPUTE = 'No it was delivered yesterday only'


def _assert_offer(state):
    assert state.values['answer'] == OFFER_REPLY and not escalations()
    assert state.values['awaiting']['action'] == 'dispute' and state.values['awaiting']['order_id'] == 'BO-100009'


def _assert_complaint_ticket(state):
    [ticket] = escalations()
    assert (ticket['reason'], ticket['priority'], ticket['order_id']) == ('complaint', 'P2', 'BO-100009')
    assert 'Wrong-item claims must be reported' in ticket['summary'] and DISPUTE in ticket['summary']
    assert ticket['ticket'] in state.values['answer'] and state.values['awaiting'] is None


def test_a_dispute_is_offered_a_ticket_and_yes_opens_it_without_the_llm(aarav, fakes, decisions):
    sent = decisions(_ans(intent='returns', return_reason='wrong_item'), _ans(intent='returns', dispute=0.9),
                     _ans(reply=0.9))
    assert 'can no longer be claimed' in aarav(WRONG_ITEM).values['answer']
    _assert_offer(aarav(DISPUTE))
    _assert_complaint_ticket(aarav('yes please'))
    assert 'disputes_answer' not in sent[0] and 'disputes_answer' in sent[1]
    assert [e['disputes_answer'] for e in router_events()] == [False, True, False]
    assert not fakes.llm.calls


def test_llm_router_dispute_is_offered_a_ticket_and_yes_opens_it(aarav, fakes):
    fakes.llm.structured(RouterDecision,
                         RouterDecision(intent='returns', order_id='BO-100009', return_reason='wrong_item'),
                         RouterDecision(intent='returns', return_reason='wrong_item', disputes_answer=True),
                         RouterDecision(intent='general', answers_last_question=True))
    aarav(WRONG_ITEM)
    _assert_offer(aarav(DISPUTE))
    _assert_complaint_ticket(aarav('yes'))
    third = fakes.llm.calls_for(RouterDecision)[2].user
    assert 'The assistant is waiting for: an answer to whether to raise a ticket' in third


def test_insisting_again_after_the_offer_opens_the_ticket(aarav, fakes):
    fakes.llm.structured(RouterDecision,
                         RouterDecision(intent='returns', order_id='BO-100009', return_reason='wrong_item'),
                         RouterDecision(intent='returns', return_reason='wrong_item', disputes_answer=True),
                         RouterDecision(intent='returns', return_reason='wrong_item', disputes_answer=True))
    aarav(WRONG_ITEM)
    aarav(DISPUTE)
    _assert_complaint_ticket(aarav("I'm telling you it came yesterday"))


def test_declining_the_offer_answers_normally_with_no_ticket(aarav, fakes):
    fakes.llm.structured(RouterDecision,
                         RouterDecision(intent='returns', order_id='BO-100009', return_reason='wrong_item'),
                         RouterDecision(intent='returns', return_reason='wrong_item', disputes_answer=True),
                         RouterDecision(intent='order', order_id='BO-100014', order_action='status'))
    aarav(WRONG_ITEM)
    aarav(DISPUTE)
    state = aarav('no thanks, where is BO-100014?')
    assert state.values['answer'].startswith('Order BO-100014 · Daily Hydration Moisturizer (100 ml)\nStatus: In Transit')
    assert state.values['awaiting'] is None and not escalations()


def test_a_normal_follow_up_after_a_refusal_routes_normally(aarav, fakes):
    fakes.llm.structured(RouterDecision,
                         RouterDecision(intent='returns', order_id='BO-100009', return_reason='wrong_item'),
                         RouterDecision(intent='order', order_id='BO-100014', order_action='status'))
    aarav(WRONG_ITEM)
    state = aarav('ok, where is BO-100014?')
    assert state.values['answer'].startswith('Order BO-100014 · Daily Hydration Moisturizer (100 ml)\nStatus: In Transit')
    assert not escalations()


def test_llm_dispute_flag_on_the_first_message_is_ignored(ask, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='order', order_id='BO-100004', order_action='status',
                                                        disputes_answer=True))
    state = ask('where is BO-100004?')
    assert state.values['answer'].startswith('Order BO-100004\nStatus: In Transit')
    assert not escalations()