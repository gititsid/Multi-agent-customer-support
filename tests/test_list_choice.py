"""Picking from the list of orders by number: "2" is read before classification, so it needs no classifier call."""
import pytest

from app.agents import router as router_module
from app.agents.router import RouterDecision, listed_choice
from app.config import settings
from app.db import connect
from tests.demo_data import AARAV
from tests.test_router_decision import _ans

LISTED = {'action': 'status', 'need': 'order_id', 'order_id': None, 'choices': ['BO-100001', 'BO-100014']}


@pytest.mark.parametrize('reply,picked', [
    ('2', 'BO-100014'), ('#2', 'BO-100014'), ('no. 2', 'BO-100014'), ('No.2', 'BO-100014'), ('number 2', 'BO-100014'),
    ('option 1', 'BO-100001'), ('Option 1', 'BO-100001'), ('2.', 'BO-100014'), ('1)', 'BO-100001'), ('  2 ', 'BO-100014'),
])
def test_a_list_number_picks_the_listed_order(reply, picked):
    assert listed_choice(reply, LISTED) == picked


@pytest.mark.parametrize('reply', ['12', '0', '3', '9', 'BO-100001', '2 bottles', 'the second one', 'two', '', '#', '-1'])
def test_anything_else_is_left_to_the_classifier(reply):
    assert listed_choice(reply, LISTED) is None


def test_a_number_means_nothing_without_a_list():
    assert listed_choice('2', None) is None
    assert listed_choice('2', {'action': 'status', 'need': 'order_id', 'order_id': None}) is None
    assert listed_choice('2', {**LISTED, 'need': 'value'}) is None


def router_events(thread='thread-1'):
    with connect() as c:
        return [r['detail'] for r in c.execute(
            "SELECT detail FROM events WHERE thread_id=%s AND kind='router' ORDER BY created_at", (thread,))]


def test_a_number_after_the_status_list_shows_that_order_without_a_router_call(ask, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='order', order_action='status'))
    assert ask('Where is my order?', customer=AARAV).values['awaiting']['choices'] == ['BO-100001', 'BO-100014']
    state = ask('2', customer=AARAV)
    assert state.values['answer'].startswith('Order BO-100014 · Daily Hydration Moisturizer (100 ml)\nStatus: In Transit')
    assert state.values['order_id'] == 'BO-100014' and state.values['awaiting'] is None
    assert len(fakes.llm.calls_for(RouterDecision)) == 1  # only the first message was classified
    last = router_events()[-1]
    assert (last['classifier'], last['classify_ms'], last['order_id'], last['answers_last_question']) == \
        ('list_choice', 0, 'BO-100014', True)


def test_a_number_after_a_change_list_keeps_the_new_value(ask, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='order', order_action='modify_phone',
                                                        new_value='9820011223'))
    ask('Change my phone number to 9820011223', customer=AARAV)
    state = ask('1', customer=AARAV)
    [pending] = state.interrupts
    assert (pending.value['type'], pending.value['order_id']) == ('modify', 'BO-100001')
    assert pending.value['summary'] == 'Change the phone number on BO-100001 (Order Placed) to: 9820011223'
    assert len(fakes.llm.calls_for(RouterDecision)) == 1


def test_an_out_of_range_number_is_classified_as_usual(ask, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='order', order_action='status'),
                         RouterDecision(intent='general'))
    ask('Where is my order?', customer=AARAV)
    ask('3', customer=AARAV)
    assert len(fakes.llm.calls_for(RouterDecision)) == 2 and router_events()[-1]['classifier'] == 'llm'


def test_decision_only_mode_makes_no_decisions_call_for_a_number(ask, fakes, monkeypatch):
    monkeypatch.setattr(settings, 'router_provider', 'decision_only')
    queue = [_ans(intent='order', order_action='status')]  # one answer: the "2" turn must not ask for another
    monkeypatch.setattr(router_module, 'decide', lambda text, questions: queue.pop(0))
    ask('Where is my order?', customer=AARAV)
    state = ask('2', customer=AARAV)
    assert state.values['answer'].startswith('Order BO-100014 · ')
    assert queue == [] and not fakes.llm.calls