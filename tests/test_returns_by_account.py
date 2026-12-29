"""Returns without an order ID ("return my order"): a signed-in customer's orders delivered in the last 14 days that
aren't refunded. One is used directly, several are listed, and the reason and seal status given with the request are
kept."""
import pytest

from app.agents import router as router_module
from app.agents.nodes import returns
from app.agents.router import RouterDecision
from app.config import settings
from app.db import connect, escalations
from app.domain.tracking import NO_ORDERS
from tests.demo_data import AARAV, ANANYA, ARJUN, ISHITA, MEERA
from tests.test_router_decision import _ans


def return_request(reason='unknown', opened=None, **fields):
    return RouterDecision(intent='returns', return_reason=reason, opened=opened, **fields)


def action_requests():
    with connect() as c:
        return c.execute('SELECT * FROM action_requests').fetchall()


def returns_events(thread='thread-1'):
    with connect() as c:
        return [r['detail'] for r in c.execute("SELECT detail FROM events WHERE thread_id=%s AND kind='returns_agent' "
                                               'ORDER BY created_at', (thread,))]


def deliver_bo_100009_three_days_ago():
    with connect() as c:
        c.execute("UPDATE orders SET delivered_at=now()-interval '3 days' WHERE id='BO-100009'")


def test_the_only_recent_delivery_is_used(ask, fakes):
    fakes.llm.structured(RouterDecision, return_request('change_of_mind', False))
    state = ask("return my order, it's sealed, I changed my mind", customer=AARAV)
    [pending] = state.interrupts  # BO-100009 was delivered 20 days ago, so only BO-100007 matches
    assert (pending.value['type'], pending.value['order_id']) == ('refund', 'BO-100007')
    assert state.values['order_id'] == 'BO-100007'
    [detail] = returns_events()
    assert (detail['lookup'], detail['matches'], detail['order_id']) == ('account', 1, 'BO-100007')


def test_without_a_reason_the_picked_order_is_named_in_the_question(ask, fakes):
    fakes.llm.structured(RouterDecision, return_request())
    answer = ask('return my order', customer=AARAV).values['answer']
    assert answer.startswith('I can help with that. Why would you like to return order BO-100007:')


def test_several_recent_deliveries_are_listed_and_the_reason_is_kept(ask, fakes):
    deliver_bo_100009_three_days_ago()
    fakes.llm.structured(RouterDecision, return_request('change_of_mind', False))
    state = ask("I want to return my order, it's sealed, I changed my mind", customer=AARAV)
    lines = state.values['answer'].splitlines()
    assert (lines[0], lines[-1]) == ('Which order would you like to return?', 'Reply with the number or the order ID.')
    assert lines[1].startswith('1. BO-100007 · Smooth Finish Conditioner (150 ml) · Delivered on ')
    assert lines[2].startswith('2. BO-100009 · Gentle Face Wash (100 ml) · Delivered on ')
    assert state.values['awaiting'] == {'action': 'return', 'need': 'order_id', 'order_id': None,
                                        'choices': ['BO-100007', 'BO-100009'], 'return_reason': 'change_of_mind',
                                        'opened': False}
    state = ask('2', customer=AARAV)
    [pending] = state.interrupts
    assert (pending.value['type'], pending.value['order_id']) == ('refund', 'BO-100009')
    assert pending.value['summary'].startswith('Standard return (sealed, within 7 days)')
    assert len(fakes.llm.calls_for(RouterDecision)) == 1  # the list number needed no router call


def test_a_list_reply_continues_the_return_in_decision_only_mode(ask, fakes, monkeypatch):
    monkeypatch.setattr(settings, 'router_provider', 'decision_only')
    queue = [_ans(intent='returns', return_reason='change_of_mind', opened='sealed'), _ans(reply=0.9)]
    monkeypatch.setattr(router_module, 'decide', lambda text, questions: queue.pop(0))
    deliver_bo_100009_three_days_ago()
    assert ask('return my order, sealed, changed my mind', customer=AARAV).values['awaiting']['choices'] == \
        ['BO-100007', 'BO-100009']
    state = ask('BO-100009', customer=AARAV)
    assert state.interrupts[0].value['order_id'] == 'BO-100009' and not fakes.llm.calls


def test_a_recent_first_delivery_is_asked_about(ask, fakes):
    fakes.llm.structured(RouterDecision, return_request())
    assert 'return order BO-100006' in ask('I want to return my order', customer=ANANYA).values['answer']


@pytest.mark.parametrize('customer,reply', [
    (MEERA, "Order BO-100004 hasn't been delivered yet (In Transit)."),
    (ARJUN, 'Order BO-100012 has already been refunded.'),
    ('CUST-009', 'Order BO-100011 was cancelled, so there is nothing to return.'),
], ids=['in transit', 'already refunded', 'cancelled'])
def test_with_no_recent_delivery_the_reply_explains_why(ask, fakes, customer, reply):
    fakes.llm.structured(RouterDecision, return_request('change_of_mind', False))
    state = ask('return my order', customer=customer)
    assert state.values['answer'].startswith(reply) and not state.interrupts and action_requests() == []
    assert returns_events()[0]['matches'] == 0


def test_a_lost_parcel_goes_to_logistics(ask, fakes):
    fakes.llm.structured(RouterDecision, return_request())
    ask('I want a refund for my order, it never arrived', customer=ISHITA)
    [ticket] = escalations()
    assert (ticket['reason'], ticket['priority'], ticket['order_id']) == ('lost_parcel', 'P2', 'BO-100013')


def test_a_customer_without_orders_is_told_so(ask, fakes):
    with connect() as c:
        c.execute("INSERT INTO customers(id,name) VALUES('CUST-999','New Customer')")
    fakes.llm.structured(RouterDecision, return_request())
    assert ask('return my order', customer='CUST-999').values['answer'] == NO_ORDERS


def test_guests_are_still_asked_to_sign_in(ask, fakes):
    fakes.llm.structured(RouterDecision, return_request('change_of_mind', False))
    assert ask('return my order').values['answer'] == returns.SIGN_IN


def test_a_skin_reaction_still_needs_no_sign_in(ask, fakes):
    fakes.llm.structured(RouterDecision, return_request('skin_reaction', True))
    ask('I want to return my order, it gave me a rash')
    [ticket] = escalations()
    assert (ticket['reason'], ticket['priority']) == ('safety', 'P1')


def test_a_corrected_order_id_continues_the_return(ask, fakes):
    fakes.llm.structured(RouterDecision, return_request('change_of_mind', False),
                         RouterDecision(intent='order', answers_last_question=True))
    state = ask('return BO-10007, sealed, changed my mind', customer=AARAV)
    assert state.values['awaiting'] == {'action': 'return', 'need': 'order_id', 'order_id': None,
                                        'return_reason': 'change_of_mind', 'opened': False}
    state = ask('sorry, BO-100007', customer=AARAV)
    assert (state.interrupts[0].value['type'], state.interrupts[0].value['order_id']) == ('refund', 'BO-100007')


def test_another_customers_order_id_waits_for_the_right_one(ask, fakes):
    fakes.llm.structured(RouterDecision, return_request('damaged', True, order_id='BO-100006'),
                         RouterDecision(intent='order', answers_last_question=True))
    state = ask('BO-100006 arrived leaking', customer=AARAV)
    assert state.values['answer'] == 'I could not find order BO-100006 on your account. Please check the order ID.'
    assert state.values['awaiting']['action'] == 'return' and state.values['order_id'] == ''
    state = ask('oh, I meant BO-100007', customer=AARAV)  # delivered 5 days ago: past the 48-hour damage window
    assert 'must be reported within 48 hours of delivery. Order BO-100007' in state.values['answer']