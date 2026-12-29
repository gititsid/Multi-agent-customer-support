import json
from datetime import datetime, timedelta, timezone

from app.db import DATA, connect, init

SEED = json.loads((DATA / 'orders.json').read_text())
CUSTOMERS = json.loads((DATA / 'customers.json').read_text())


def _orders():
    with connect() as c:
        return {r['id']: r for r in c.execute('SELECT * FROM orders')}


def _row_versions(table):
    """Each row's xmin: it changes whenever a row is rewritten, even with the same values."""
    with connect() as c:
        return {r['id']: r['v'] for r in c.execute(f'SELECT id, xmin::text AS v FROM {table}')}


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


# Customers and tracking data

def test_seed_adds_customers_and_tracking_columns(db):
    rows = _orders()
    now = datetime.now(timezone.utc)
    assert len(rows) == 14
    for o in SEED:
        row = rows[o['id']]
        assert (row['customer_id'], row['courier'], row['tracking_number']) == \
            (o['customer_id'], o['courier'], o['tracking_number'])
        assert abs(row['placed_at'] - (now - timedelta(days=o['placed_days_ago']))) < timedelta(minutes=5)
        if o['expected_delivery_in_days'] is None:
            assert row['expected_delivery_at'] is None
        else:
            expected = now + timedelta(days=o['expected_delivery_in_days'])
            assert abs(row['expected_delivery_at'] - expected) < timedelta(minutes=5)


def test_every_order_belongs_to_a_seeded_customer(db):
    with connect() as c:
        customers = {r['id']: r['name'] for r in c.execute('SELECT id, name FROM customers')}
        orphans = c.execute('SELECT id FROM orders WHERE customer_id IS NULL OR customer_id NOT IN '
                            '(SELECT id FROM customers)').fetchall()
    assert customers == {x['id']: x['name'] for x in CUSTOMERS} and orphans == []
    aarav = sorted(oid for oid, row in _orders().items() if row['customer_id'] == 'CUST-001')
    assert aarav == ['BO-100001', 'BO-100007', 'BO-100009', 'BO-100014']


def test_seeding_again_rewrites_no_row(db):
    before = _row_versions('orders'), _row_versions('customers')
    init()
    assert (_row_versions('orders'), _row_versions('customers')) == before


def test_backfill_fills_only_missing_tracking_values(db):
    with connect() as c:
        c.execute("UPDATE orders SET status='Out for Delivery', courier='DTDC', customer_id=NULL, placed_at=NULL, "
                  "tracking_number=NULL, expected_delivery_at=NULL WHERE id='BO-100004'")
    untouched = {oid: v for oid, v in _row_versions('orders').items() if oid != 'BO-100004'}
    init()
    row = _orders()['BO-100004']
    assert (row['status'], row['courier']) == ('Out for Delivery', 'DTDC')  # existing values are kept
    assert (row['customer_id'], row['tracking_number']) == ('CUST-004', 'BD7845120369')
    assert row['placed_at'] is not None and row['expected_delivery_at'] is not None
    assert {oid: v for oid, v in _row_versions('orders').items() if oid != 'BO-100004'} == untouched


def test_backfill_keeps_placed_at_before_an_old_delivery(db):
    """An order seeded weeks ago keeps its delivered_at, so placed_at is set relative to it, not to now."""
    delivered = datetime.now(timezone.utc) - timedelta(days=40)
    with connect() as c:
        c.execute("UPDATE orders SET delivered_at=%s, placed_at=NULL WHERE id='BO-100009'", (delivered,))
    init()
    row = _orders()['BO-100009']
    assert row['delivered_at'] == delivered
    assert row['placed_at'] == delivered - timedelta(days=4)  # seeded 24 days ago, delivered 20 days ago


def test_old_orders_get_the_new_columns_without_an_owner(db):
    with connect() as c:
        c.execute("INSERT INTO orders(id,customer,status,amount) VALUES('ORD-1001','Customer 1','Delivered',49.99)")
    init()
    row = _orders()['ORD-1001']
    assert (row['customer_id'], row['placed_at'], row['courier']) == (None, None, None)