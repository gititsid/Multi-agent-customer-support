import json
from datetime import datetime, timedelta, timezone

from app.db import DATA, connect, init

SEED = json.loads((DATA / 'orders.json').read_text())


def _orders():
    with connect() as c:
        return {r['id']: r for r in c.execute('SELECT * FROM orders')}


def test_init_is_idempotent(db):
    init()
    init()
    assert set(_orders()) == {o['id'] for o in SEED}


def test_seed_converts_delivered_days_ago_to_timestamps(db):
    rows = _orders()
    now = datetime.now(timezone.utc)
    for o in SEED:
        row = rows[o['id']]
        if o['delivered_days_ago'] is None:
            assert row['delivered'] is False and row['delivered_at'] is None
        else:
            expected = now - timedelta(days=o['delivered_days_ago'])
            assert row['delivered'] is True
            assert abs(row['delivered_at'] - expected) < timedelta(minutes=5)


def test_seed_fills_bareonn_columns(db):
    row = _orders()['BO-100002']
    assert (row['product'], row['payment_mode'], row['pin_code'], row['final_sale']) == \
        ('Gentle Face Wash (100 ml)', 'COD', '411038', False)
    assert float(row['amount']) == 249.0


def test_init_adds_new_columns_to_an_old_orders_table(db):
    with connect() as c:
        c.execute('DROP TABLE orders')
        c.execute('CREATE TABLE orders(id TEXT PRIMARY KEY,customer TEXT,status TEXT,amount NUMERIC(12,2),'
                  'delivered BOOLEAN DEFAULT FALSE,refunded BOOLEAN DEFAULT FALSE)')
        c.execute("INSERT INTO orders(id,customer,status,amount) VALUES('ORD-1001','Customer 1','Delivered',49.99)")
    init()
    rows = _orders()
    assert rows['ORD-1001']['product'] is None and rows['ORD-1001']['final_sale'] is False
    assert rows['BO-100001']['status'] == 'Order Placed'
