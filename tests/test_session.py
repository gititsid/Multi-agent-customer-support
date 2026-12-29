"""Demo sign-in: a signed session cookie names the customer, and every chat turn knows who is signed in."""
import base64
import json

from app.agents.router import RouterDecision
from app.db import connect

GUEST = {'customer_id': None, 'name': None}


def sign_in(client, customer_id):
    return client.post('/api/session', json={'customer_id': customer_id})


def _router_events(thread):
    with connect() as c:
        return [r['detail'] for r in c.execute(
            "SELECT detail FROM events WHERE thread_id=%s AND kind='router' ORDER BY created_at", (thread,))]


def test_customers_are_listed_for_the_sign_in_menu(client):
    customers = client.get('/api/customers').json()
    assert len(customers) == 11
    assert customers[0] == {'id': 'CUST-001', 'name': 'Aarav Mehta'}
    assert customers[-1] == {'id': 'CUST-011', 'name': 'Ishita Banerjee'}


def test_signing_in_sets_a_signed_cookie(client):
    assert client.get('/api/session').json() == GUEST
    response = sign_in(client, 'CUST-004')
    assert response.json() == {'customer_id': 'CUST-004', 'name': 'Meera Joshi'}
    cookie = response.headers['set-cookie'].lower()
    assert cookie.startswith('bareonn_session=')
    assert 'httponly' in cookie and 'samesite=lax' in cookie and 'max-age=604800' in cookie
    assert client.get('/api/session').json() == {'customer_id': 'CUST-004', 'name': 'Meera Joshi'}


def test_switching_customers_replaces_the_sign_in(client):
    sign_in(client, 'CUST-004')
    assert sign_in(client, 'CUST-001').json()['name'] == 'Aarav Mehta'
    assert client.get('/api/session').json() == {'customer_id': 'CUST-001', 'name': 'Aarav Mehta'}


def test_unknown_or_malformed_customers_are_rejected(client):
    sign_in(client, 'CUST-004')
    assert sign_in(client, 'CUST-999').status_code == 404
    for bad in ('cust-4', 'CUST-0004', 'CUST-004; DROP TABLE orders', 42):
        assert sign_in(client, bad).status_code == 422
    assert client.get('/api/session').json()['customer_id'] == 'CUST-004'  # a failed sign-in changes nothing


def test_null_signs_out(client):
    sign_in(client, 'CUST-004')
    assert sign_in(client, None).json() == GUEST
    assert client.get('/api/session').json() == GUEST


def test_a_tampered_cookie_counts_as_a_guest(client):
    sign_in(client, 'CUST-001')
    signature = client.cookies.get('bareonn_session').split('.', 1)[1]
    forged = base64.b64encode(json.dumps({'customer_id': 'CUST-004', 'name': 'Meera Joshi'}).encode()).decode()
    client.cookies.clear()
    client.cookies.set('bareonn_session', f'{forged}.{signature}')
    assert client.get('/api/session').json() == GUEST


def test_the_signed_in_customer_reaches_the_graph(client, fakes):
    from app import main
    fakes.llm.structured(RouterDecision, RouterDecision(intent='general'), RouterDecision(intent='general'))
    sign_in(client, 'CUST-004')
    thread = client.post('/api/chat', json={'question': 'hello'}).json()['thread_id']
    assert main.workflow.get_state({'configurable': {'thread_id': thread}}).values['customer_id'] == 'CUST-004'
    sign_in(client, None)
    guest = client.post('/api/chat', json={'question': 'hello'}).json()['thread_id']
    assert main.workflow.get_state({'configurable': {'thread_id': guest}}).values['customer_id'] is None
    assert [e['signed_in'] for e in _router_events(thread) + _router_events(guest)] == [True, False]


def test_ask_passes_the_customer_to_the_graph(ask, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='general'), RouterDecision(intent='general'))
    assert ask('hello', customer='CUST-001').values['customer_id'] == 'CUST-001'
    assert ask('hello again', thread='thread-2').values['customer_id'] is None
    assert [e['signed_in'] for e in _router_events('thread-1') + _router_events('thread-2')] == [True, False]