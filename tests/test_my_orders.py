"""Questions about the customer's orders in general ("Do I have any delivered orders?"): their recent orders with each
status, from one query. Replying with a number or an order ID shows that order's full tracking."""
import pytest

from app import db as app_db
from app.agents.nodes.orders import LIST_SIGN_IN, NO_ORDERS
from app.agents.router import RouterDecision
from app.db import connect
from tests.demo_data import AARAV, MEERA, sign_in

LIST = RouterDecision(intent='order', order_action='list')
TRACK = 'Reply with the number or the order ID for full tracking details.'


def test_the_customers_recent_orders_are_listed_with_their_status(ask, fakes):
    fakes.llm.structured(RouterDecision, LIST)
    state = ask('Do I have any delivered orders?', customer=AARAV)
    lines = state.values['answer'].splitlines()
    assert (lines[0], lines[-1], len(lines)) == ('Your recent orders:', TRACK, 6)
    assert lines[1].startswith('1. BO-100001 · Daily Clean Shampoo (200 ml) · Order Placed, expected ')
    assert lines[2].startswith('2. BO-100014 · Daily Hydration Moisturizer (100 ml) · In Transit, expected ')
    assert lines[3].startswith('3. BO-100007 · Smooth Finish Conditioner (150 ml) · Delivered on ')
    assert lines[4].startswith('4. BO-100009 · Gentle Face Wash (100 ml) · Delivered on ')
    assert state.values['awaiting'] == {'action': 'status', 'need': 'order_id', 'order_id': None,
                                        'choices': ['BO-100001', 'BO-100014', 'BO-100007', 'BO-100009']}


def test_a_number_from_the_list_shows_that_orders_tracking(ask, fakes):
    fakes.llm.structured(RouterDecision, LIST)
    ask('Do I have any delivered orders?', customer=AARAV)
    answer = ask('3', customer=AARAV).values['answer']
    assert answer.startswith('Order BO-100007 · Smooth Finish Conditioner (150 ml)\nStatus: Delivered\n')
    assert '\nDelivered on ' in answer


def test_a_customer_with_one_order_gets_its_tracking(ask, fakes):
    fakes.llm.structured(RouterDecision, LIST)
    answer = ask('show me all my orders', customer=MEERA).values['answer']
    assert answer.startswith('Order BO-100004 · Refreshing Body Wash (250 ml)\nStatus: In Transit')


def test_a_customer_without_orders_is_told_so(ask, fakes):
    with connect() as c:
        c.execute("INSERT INTO customers(id,name) VALUES('CUST-999','New Customer')")
    fakes.llm.structured(RouterDecision, LIST)
    assert ask('what did I order?', customer='CUST-999').values['answer'] == NO_ORDERS


def test_a_guest_is_asked_to_sign_in(ask, fakes, monkeypatch):
    monkeypatch.setattr('app.agents.nodes.orders.customer_orders', lambda *a: pytest.fail('no account lookup'))
    fakes.llm.structured(RouterDecision, LIST)
    state = ask('Do I have any delivered orders?')
    assert state.values['answer'] == LIST_SIGN_IN
    assert state.values['awaiting'] == {'action': 'status', 'need': 'order_id', 'order_id': None}


def test_a_question_about_all_orders_lists_them_even_after_one_was_discussed(ask, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='order', order_id='BO-100014', order_action='status'),
                         RouterDecision(intent='order', order_action='list', same_order=True))
    ask('Where is BO-100014?', customer=AARAV)
    assert ask('do I have any delivered orders?', customer=AARAV).values['answer'].startswith('Your recent orders:\n')


def test_the_list_uses_one_query_and_no_extra_llm_call(client, fakes, monkeypatch):
    fakes.llm.structured(RouterDecision, LIST)
    sign_in(client, AARAV)
    checkouts, real = [], app_db.connect
    monkeypatch.setattr(app_db, 'connect', lambda: checkouts.append(1) or real())
    body = client.post('/api/chat', json={'question': 'Do I have any delivered orders?'}).json()
    assert body['answer'].startswith('Your recent orders:')
    assert len(checkouts) == 3  # turn_context, customer_orders, finish_turn
    assert len(fakes.llm.calls) == 1  # the router only