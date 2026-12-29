"""Replays of two conversations that went wrong, in decision_only mode like the live console.

The Decisions answers are scripted, including whether each message is about the order discussed just before, so these
tests check what the agents do with those answers. scripts/check_router.py checks the real router on such messages."""
import pytest

from app.agents import router as router_module
from app.agents.router import RouterDecision
from app.config import settings
from app.db import connect, get_order
from app.domain.tracking import invalid_order_id_reply
from tests.demo_data import AARAV, ROHAN
from tests.test_router_decision import _ans


@pytest.fixture
def decisions(fakes, monkeypatch):
    """decision_only router: each call takes the next scripted answer; returns the questions sent, one dict per call."""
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


def router_events(thread='thread-1'):
    with connect() as c:
        return [r['detail'] for r in c.execute(
            "SELECT detail FROM events WHERE thread_id=%s AND kind='router' ORDER BY created_at", (thread,))]


def test_aarav_asks_about_his_orders_without_order_ids(ask, decide, fakes, decisions):
    sent = decisions(
        _ans(intent='order', order_action='status'),                                # Where is my oder ?
        _ans(intent='order', order_action='list', same_order=0.1),                  # Do i have any delivered order ?
        _ans(intent='general', topic='verification'),                               # do you know my name
        _ans(intent='order', order_action='cancel'),                                # cancel my order
        _ans(intent='returns', return_reason='unknown', same_order=0.2),            # return my order
        _ans(intent='returns', return_reason='damaged', same_order=0.9),            # damaged
        _ans(intent='order', order_action='cancel', same_order=0.1))                # Cancel my order
    fakes.llm.reply('Yes, you are signed in as Aarav Mehta.')

    def aarav(question):
        return ask(question, customer=AARAV)

    listed = aarav('Where is my oder ?').values['answer']
    assert listed.startswith('Your orders in progress:\n1. BO-100001 · ') and '\n2. BO-100014 · ' in listed

    tracked = aarav('2').values['answer']  # a list number: no router call
    assert tracked.startswith('Order BO-100014 · Daily Hydration Moisturizer (100 ml)\nStatus: In Transit')

    # Before the fix: BO-100014's tracking again.
    orders = aarav('Do i have any delivered order ?').values['answer'].splitlines()
    assert orders[0] == 'Your recent orders:'
    assert [row.split(' · ')[0] for row in orders[1:5]] == ['1. BO-100001', '2. BO-100014', '3. BO-100007', '4. BO-100009']
    assert ' · Delivered on ' in orders[3] and ' · Delivered on ' in orders[4]
    assert 'about order BO-100014' in sent[1]['same_order']['instructions']

    # Before the fix: "I don't know your name yet", followed by a policy Sources block.
    name = aarav('do you know my name')
    assert name.values['answer'] == 'Yes, you are signed in as Aarav Mehta.'
    assert 'Signed-in customer: Aarav Mehta' in fakes.llm.calls_for(None)[-1].user
    assert not [c for c in fakes.index.calls if c[0] == 'query']

    # Before the fix: "BO-100014 can't be cancelled". BO-100001 is his only order that can still be cancelled.
    cancel = aarav('cancel my order')
    assert cancel.interrupts[0].value['order_id'] == 'BO-100001' and 'same_order' not in sent[3]
    decide(True)
    assert get_order('BO-100001')['status'] == 'Cancelled'

    # Before the fix: "BO-100014 hasn't been delivered". BO-100007 is his only order delivered in the last 14 days.
    returned = aarav('return my order').values['answer']
    assert returned.startswith('I can help with that. Why would you like to return order BO-100007:')
    assert 'about order BO-100001' in sent[4]['same_order']['instructions']

    damaged = aarav('damaged').values['answer']  # about BO-100007, the order the bot just asked about
    assert damaged.startswith('Damage, leakage and broken-pump claims must be reported within 48 hours of delivery. '
                              'Order BO-100007 was delivered 5 days ago')

    # Before the fix: "BO-100007 has already been delivered". Nothing can be cancelled now, and BO-100014 is in
    # transit, so the reply explains refusing it at the doorstep.
    last = aarav('Cancel my order').values['answer']
    assert last.startswith("Order BO-100014 is already in transit, so it can't be cancelled")

    events = router_events()
    assert [e['classifier'] for e in events] == ['decision', 'list_choice'] + ['decision'] * 6
    assert [(e['earlier_order'], e['same_order']) for e in events[2:]] == [
        ('BO-100014', False), (None, False), (None, False), ('BO-100001', False), ('BO-100007', True),
        ('BO-100007', False)]
    assert len(sent) == 7 and not fakes.llm.calls_for(RouterDecision)


def test_rohan_asks_about_an_order_that_is_not_his(ask, fakes, decisions):
    status = _ans(intent='order', order_action='status')
    decisions(status, status, status)
    first = ask('Where is my order?', customer=ROHAN).values['answer']
    assert first.startswith('Order BO-100003 · The Face Duo')

    # Before the fix: BO-100003's tracking again, because "B0" (with a zero) wasn't read as an order ID.
    second = ask('where is B0-100007', customer=ROHAN).values['answer']
    assert second.startswith('I could not find order BO-100007 on your account.')

    third = ask('where is BO-10007', customer=ROHAN).values['answer']
    assert third == invalid_order_id_reply('BO-10007')