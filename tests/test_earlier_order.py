"""Reusing the order from earlier in the conversation: an order or return request only reuses it when the router says
the latest message is about it, and only while that order is in the recent messages the router reads."""
import pytest

from app.agents import router as router_module
from app.agents.router import RouterDecision
from app.config import settings
from app.db import connect
from tests.demo_data import AARAV
from tests.test_router_decision import _ans


def order_request(order_id=None, action='status', **fields):
    return RouterDecision(intent='order', order_id=order_id, order_action=action, **fields)


def router_events(thread='thread-1'):
    with connect() as c:
        return [r['detail'] for r in c.execute(
            "SELECT detail FROM events WHERE thread_id=%s AND kind='router' ORDER BY created_at", (thread,))]


def test_a_follow_up_about_the_earlier_order_keeps_it(ask, fakes):
    fakes.llm.structured(RouterDecision, order_request('BO-100004'), order_request(same_order=True))
    ask('Where is BO-100004?')
    state = ask('has it shipped yet?')
    assert state.values['order_id'] == 'BO-100004' and state.values['answer'].startswith('Order BO-100004\n')
    assert 'Order discussed earlier: BO-100004.' in fakes.llm.calls_for(RouterDecision)[1].user
    assert (router_events()[-1]['earlier_order'], router_events()[-1]['same_order']) == ('BO-100004', True)


def test_a_guest_request_not_about_the_earlier_order_asks_for_the_order_id(ask, fakes):
    fakes.llm.structured(RouterDecision, order_request('BO-100004'), order_request())
    ask('Where is BO-100004?')
    state = ask('and my other order?')
    assert state.values['order_id'] == '' and state.values['answer'].startswith('Please share your order ID.')


def test_a_signed_in_request_not_about_the_earlier_order_uses_the_account(ask, fakes):
    fakes.llm.structured(RouterDecision, order_request('BO-100014'), order_request(action='cancel'))
    ask('Where is BO-100014?', customer=AARAV)
    state = ask('cancel my order', customer=AARAV)
    assert state.interrupts[0].value['order_id'] == 'BO-100001'  # his only order that can still be cancelled


def test_an_llm_order_id_from_earlier_messages_needs_same_order(ask, fakes):
    fakes.llm.structured(RouterDecision, order_request('BO-100014'), order_request('BO-100014', action='cancel'))
    ask('Where is BO-100014?', customer=AARAV)
    assert ask('cancel my order', customer=AARAV).interrupts[0].value['order_id'] == 'BO-100001'


def test_an_order_id_in_the_message_always_wins(ask, fakes):
    fakes.llm.structured(RouterDecision, order_request('BO-100004'), order_request(same_order=True))
    ask('Where is BO-100004?')
    assert ask('has BO-100005 shipped?').values['order_id'] == 'BO-100005'


def test_other_messages_keep_the_remembered_order(ask, fakes):
    fakes.llm.structured(RouterDecision, order_request('BO-100004'), RouterDecision(intent='policy', topic='shipping'),
                         order_request(same_order=True))
    ask('Where is BO-100004?')
    assert ask('how long does delivery usually take?').values['order_id'] == 'BO-100004'
    assert ask('so has it shipped?').values['answer'].startswith('Order BO-100004\n')


# The Decisions API question

@pytest.fixture
def decisions(monkeypatch):
    """decision_only router with one scripted answer for every call; returns the questions sent."""
    monkeypatch.setattr(settings, 'router_provider', 'decision_only')
    monkeypatch.setattr(router_module, 'event', lambda *a, **k: None)
    sent = []

    def script(answers):
        monkeypatch.setattr(router_module, 'decide', lambda text, questions: sent.append(questions) or answers)
        return sent
    return script


TRACKED = [{'role': 'user', 'content': 'Where is BO-100004?'},
           {'role': 'assistant', 'content': 'Order BO-100004\nStatus: In Transit'}]
LATER = [{'role': 'user' if n % 2 == 0 else 'assistant', 'content': f'message {n}'} for n in range(6)]


def _turn(question, history, order_id='BO-100004'):
    return {'question': question, 'thread_id': 't', 'history': history, 'order_id': order_id}


def test_the_question_names_the_earlier_order(decisions, fakes):
    sent = decisions(_ans(intent='order', order_action='status', same_order=0.9))
    assert router_module.router(_turn('has it shipped?', TRACKED))['order_id'] == 'BO-100004'
    question = sent[0]['same_order']
    assert question['type'] == 'noul' and 'about order BO-100004' in question['instructions']
    assert not fakes.llm.calls


def test_an_earlier_order_out_of_view_is_not_asked_about_or_reused(decisions, fakes):
    sent = decisions(_ans(intent='order', order_action='status', same_order=0.9))
    out = router_module.router(_turn('has it shipped?', TRACKED + LATER))  # BO-100004 is now 8 messages back
    assert 'same_order' not in sent[0] and out['order_id'] == ''
    router_module.router(_turn('has it shipped?', TRACKED, order_id=''))  # nothing remembered
    assert 'same_order' not in sent[1]


def test_no_means_the_earlier_order_is_not_used(decisions, fakes):
    decisions(_ans(intent='order', order_action='status', same_order=0.2))
    assert router_module.router(_turn('do I have any delivered orders?', TRACKED))['order_id'] == ''


def test_other_messages_keep_the_order_whatever_the_answer(decisions, fakes):
    decisions(_ans(intent='policy', topic='returns', same_order=0.1))
    assert router_module.router(_turn('what is the return window?', TRACKED))['order_id'] == 'BO-100004'