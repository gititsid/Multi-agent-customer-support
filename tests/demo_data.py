"""The demo customers and orders the tests rely on, read from the files the app seeds."""
import json

from app.db import DATA

ORDERS = {o['id']: o for o in json.loads((DATA / 'orders.json').read_text())}
AARAV, ROHAN, MEERA, ANANYA, ARJUN, ISHITA = 'CUST-001', 'CUST-003', 'CUST-004', 'CUST-006', 'CUST-010', 'CUST-011'


def owner_of(order_id):
    """The customer_id that owns a demo order: cancelling, changing or returning it needs that sign-in."""
    return ORDERS[order_id]['customer_id']


def sign_in(client, customer_id):
    """Sign a TestClient in (None signs out), the way the console's "Signed in as" menu does."""
    response = client.post('/api/session', json={'customer_id': customer_id})
    assert response.status_code == 200, response.text
    return response.json()