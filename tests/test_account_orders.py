"""Signed-in requests without an order ID: one query for the customer's recent orders, then only the orders whose
status allows the request. One match is used directly, several are listed and the customer picks one."""
import pytest

from app import db as app_db
from app.agents import router as router_module
from app.agents.nodes.orders import NO_ORDERS, NOTHING_IN_PROGRESS
from app.agents.router import RouterDecision
from app.db import connect, escalations, get_order
from tests.demo_data import AARAV, ANANYA, ISHITA, MEERA, sign_in

LIST_TAIL = 'Reply with the number or the order ID for full tracking details.'


def order_request(action, new_value=None):
    return RouterDecision(intent='order', order_action=action, new_value=new_value)


def picked():
    """The reply to a list: the router says it answers the question; the order ID comes from the message."""
    return RouterDecision(intent='order', answers_last_question=True)


def action_requests():
    with connect() as c:
        return c.execute('SELECT * FROM action_requests ORDER BY created_at').fetchall()


def account_events(thread='thread-1'):
    with connect() as c:
        return [r['detail'] for r in c.execute("SELECT detail FROM events WHERE thread_id=%s AND kind='order_agent' "
                                               'ORDER BY created_at', (thread,))]


# Where is my order?

def test_one_order_in_progress_gets_its_full_tracking_reply(ask, fakes):
    fakes.llm.structured(RouterDecision, order_request('status'))
    state = ask('Where is my order?', customer=MEERA)
    lines = state.values['answer'].splitlines()
    assert lines[:2] == ['Order BO-100004 · Refreshing Body Wash (250 ml)', 'Status: In Transit']
    assert lines[-1] == 'Courier: Blue Dart · Tracking number: BD7845120369'
    assert state.values['order_id'] == 'BO-100004' and state.values['awaiting'] is None
    [detail] = account_events()
    assert (detail['lookup'], detail['matches'], detail['order_id']) == ('account', 1, 'BO-100004')


def test_several_orders_in_progress_are_listed_and_an_order_id_picks_one(ask, fakes):
    fakes.llm.structured(RouterDecision, order_request('status'), picked())
    state = ask('Where is my order?', customer=AARAV)
    lines = state.values['answer'].splitlines()
    assert lines[0] == 'Your orders in progress:' and lines[-1] == LIST_TAIL and len(lines) == 4
    assert lines[1].startswith('1. BO-100001 · Daily Clean Shampoo (200 ml) · Order Placed, expected ')
    assert lines[2].startswith('2. BO-100014 · Daily Hydration Moisturizer (100 ml) · In Transit, expected ')
    assert state.values['awaiting'] == {'action': 'status', 'need': 'order_id', 'order_id': None,
                                        'choices': ['BO-100001', 'BO-100014']}
    detail = account_events()[0]
    assert (detail['matches'], detail['order_id']) == (2, None)  # the event never lists the customer's orders

    state = ask('BO-100014', customer=AARAV)
    assert state.values['answer'].startswith('Order BO-100014 · Daily Hydration Moisturizer (100 ml)\nStatus: In Transit')
    assert 'Tracking number: BD7845133590' in state.values['answer'] and state.values['awaiting'] is None


def test_with_nothing_in_progress_the_newest_order_is_shown(ask, fakes):
    fakes.llm.structured(RouterDecision, order_request('status'))
    answer = ask('Where is my order?', customer=ANANYA).values['answer']
    assert answer.startswith('Order BO-100006 · Daily Nourish Body Lotion (200 ml)\nStatus: Delivered\n')
    assert '\nDelivered on ' in answer


def test_a_customer_without_orders_is_told_so(ask, fakes):
    with connect() as c:
        c.execute("INSERT INTO customers(id,name) VALUES('CUST-999','New Customer')")
    fakes.llm.structured(RouterDecision, order_request('status'), order_request('cancel'))
    assert ask('Where is my order?', customer='CUST-999').values['answer'] == NO_ORDERS
    assert ask('Cancel my order', customer='CUST-999').values['answer'] == NO_ORDERS


# Cancel or change my order: only orders whose status allows it

def test_cancel_uses_the_only_cancellable_order(ask, fakes):
    fakes.llm.structured(RouterDecision, order_request('cancel'))
    state = ask('Cancel my order', customer=AARAV)  # BO-100014 is in transit, so it is never offered
    [pending] = state.interrupts
    assert (pending.value['type'], pending.value['order_id'], pending.value['amount']) == ('cancel', 'BO-100001', 299.0)
    assert 'BO-100014' not in pending.value['summary']


def test_two_cancellable_orders_are_listed(ask, fakes):
    with connect() as c:
        c.execute("UPDATE orders SET status='Order Placed' WHERE id='BO-100014'")
    fakes.llm.structured(RouterDecision, order_request('cancel'))
    state = ask('Cancel my order', customer=AARAV)
    lines = state.values['answer'].splitlines()
    assert lines[0] == 'Which order would you like to cancel?' and lines[-1] == 'Reply with the number or the order ID.'
    assert state.values['awaiting']['choices'] == ['BO-100001', 'BO-100014'] and not state.interrupts


def test_a_change_lists_every_order_that_allows_it_and_keeps_the_new_value(ask, fakes):
    fakes.llm.structured(RouterDecision, order_request('modify_phone', '98200 11223'), picked())
    state = ask('Change my phone number to 98200 11223', customer=AARAV)
    assert state.values['answer'].startswith('Which order should I change the phone number on?\n1. BO-100001')
    assert state.values['awaiting'] == {'action': 'modify_phone', 'need': 'order_id', 'order_id': None,
                                        'choices': ['BO-100001', 'BO-100014'], 'new_value': '9820011223'}
    state = ask('BO-100001', customer=AARAV)  # no need to type the number again
    [pending] = state.interrupts
    assert pending.value['summary'] == 'Change the phone number on BO-100001 (Order Placed) to: 9820011223'


def test_an_address_fix_after_dispatch_is_listed_and_becomes_a_courier_ticket(ask, fakes):
    address = 'Flat 14, Sea View Apartments, Bandra West, Mumbai'
    fakes.llm.structured(RouterDecision, order_request('modify_address', address), picked())
    state = ask(f'Change my delivery address to {address}', customer=AARAV)
    assert state.values['awaiting']['choices'] == ['BO-100001', 'BO-100014']
    state = ask('BO-100014', customer=AARAV)
    [ticket] = escalations()
    assert (ticket['reason'], ticket['order_id']) == ('address_update', 'BO-100014') and address in ticket['summary']
    assert not state.interrupts and action_requests() == []


def test_an_order_that_cannot_be_cancelled_gets_the_policy_reply(ask, fakes):
    fakes.llm.structured(RouterDecision, order_request('cancel'))
    state = ask('Cancel my order', customer=MEERA)
    assert 'refuse the parcel at the doorstep' in state.values['answer'] and 'Which order' not in state.values['answer']
    assert not state.interrupts and action_requests() == [] and state.values['order_id'] == 'BO-100004'
    [detail] = account_events()
    assert (detail['matches'], detail['order_id'], detail['found']) == (0, 'BO-100004', False)


def test_an_out_for_delivery_order_cannot_be_changed(ask, fakes):
    fakes.llm.structured(RouterDecision, order_request('modify_address'))
    answer = ask('I need to change my address', customer='CUST-005').values['answer']
    assert "already out for delivery, so its address and phone number can't be changed" in answer


def test_nothing_in_progress_means_nothing_to_cancel(ask, fakes):
    fakes.llm.structured(RouterDecision, order_request('cancel'))
    assert ask('Cancel my order', customer=ANANYA).values['answer'] == NOTHING_IN_PROGRESS
    assert get_order('BO-100006')['status'] == 'Delivered'


def test_cancelling_a_lost_parcel_opens_a_logistics_ticket(ask, fakes):
    fakes.llm.structured(RouterDecision, order_request('cancel'))
    state = ask('Cancel my order', customer=ISHITA)
    [ticket] = escalations()
    assert (ticket['reason'], ticket['priority'], ticket['order_id']) == ('lost_parcel', 'P2', 'BO-100013')
    assert ticket['ticket'] in state.values['answer']


def test_a_wrong_order_id_suggests_the_account_lookup(ask, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='order', order_id='BO-999999', order_action='status'))
    answer = ask('where is BO-999999?', customer=AARAV).values['answer']
    assert answer == ('I could not find order BO-999999 on your account. Please check the order ID, or ask '
                      '"where is my order?" to see your recent orders.')


# The router side of a list reply

LISTED = {'action': 'modify_phone', 'need': 'order_id', 'order_id': None, 'choices': ['BO-100001', 'BO-100014'],
          'new_value': '9820011223'}


def test_the_router_is_told_which_orders_were_listed():
    assert router_module.awaited_label(LISTED) == ('which of the listed orders they mean (1 = BO-100001, '
                                                   '2 = BO-100014), by list number or order ID')


def test_a_reply_without_a_value_continues_with_the_value_from_the_request():
    reply = router_module._apply_awaiting(picked(), LISTED, 'BO-100014')
    assert (reply.order_action, reply.new_value) == ('modify_phone', '9820011223')
    newer = router_module._apply_awaiting(picked(), LISTED, 'BO-100014, actually use 9930011223')
    assert newer.new_value == '9930011223'


# One query and no extra LLM call, and the owner rules still hold

def _count_checkouts(monkeypatch):
    checkouts = []
    real = app_db.connect

    def counting():
        checkouts.append(1)
        return real()
    monkeypatch.setattr(app_db, 'connect', counting)
    return checkouts


def test_a_first_message_lookup_uses_three_round_trips_and_one_llm_call(client, fakes, monkeypatch):
    fakes.llm.structured(RouterDecision, order_request('status'))
    sign_in(client, AARAV)
    checkouts = _count_checkouts(monkeypatch)
    body = client.post('/api/chat', json={'question': 'Where is my order?'}).json()
    assert body['answer'].startswith('Your orders in progress:')
    assert len(checkouts) == 3  # turn_context, customer_orders, finish_turn
    assert len(fakes.llm.calls) == 1  # the router: the reply is a template


def test_a_follow_up_lookup_also_uses_three_round_trips(client, fakes, monkeypatch):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='general'), order_request('status'))
    sign_in(client, MEERA)
    thread = client.post('/api/chat', json={'question': 'hello'}).json()['thread_id']
    checkouts, llm_calls = _count_checkouts(monkeypatch), len(fakes.llm.calls)
    body = client.post('/api/chat', json={'question': 'Where is my order?', 'thread_id': thread}).json()
    assert body['answer'].startswith('Order BO-100004 · Refreshing Body Wash (250 ml)')
    assert len(checkouts) == 3  # turn_context in /api/chat (reused by load_memory), customer_orders, finish_turn
    assert len(fakes.llm.calls) - llm_calls == 1  # the router only


def test_a_first_message_cancel_without_an_id_still_saves_the_owner(client, fakes):
    fakes.llm.structured(RouterDecision, order_request('cancel'), RouterDecision(intent='general'))
    sign_in(client, AARAV)
    paused = client.post('/api/chat', json={'question': 'Cancel my order'}).json()
    assert paused['status'] == 'approval_required' and paused['approval']['order_id'] == 'BO-100001'
    thread = paused['thread_id']
    assert app_db.get_memory(thread)['customer_id'] == AARAV
    assert client.post('/api/chat', json={'question': 'any news?', 'thread_id': thread}).status_code == 409
    assert client.post('/api/approve', json={'thread_id': thread, 'approved': True}).status_code == 200
    assert client.post('/api/chat', json={'question': 'thanks', 'thread_id': thread}).status_code == 200
    assert get_order('BO-100001')['status'] == 'Cancelled'


@pytest.mark.parametrize('action', ['status', 'cancel', 'modify_phone'])
def test_a_guest_without_an_order_id_never_gets_an_account_lookup(ask, fakes, monkeypatch, action):
    monkeypatch.setattr('app.agents.nodes.orders.customer_orders', lambda *a: pytest.fail('no account lookup'))
    fakes.llm.structured(RouterDecision, order_request(action))
    assert 'Which order' not in ask('about my order').values['answer']