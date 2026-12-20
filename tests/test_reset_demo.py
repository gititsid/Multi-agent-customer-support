from app.db import connect
from scripts import reset_demo


def _status(order_id):
    with connect() as c:
        return c.execute('SELECT status FROM orders WHERE id=%s', (order_id,)).fetchone()['status']


def test_refuses_to_run_without_yes(db, capsys):
    with connect() as c:
        c.execute("UPDATE orders SET status='Cancelled' WHERE id='BO-100001'")
    assert reset_demo.main([]) != 0
    assert '--yes' in capsys.readouterr().err
    assert _status('BO-100001') == 'Cancelled'


def test_reseeds_orders_with_yes(db):
    with connect() as c:
        c.execute("UPDATE orders SET status='Cancelled' WHERE id='BO-100001'")
        c.execute("INSERT INTO orders(id,customer,status,amount) VALUES('ORD-1001','Customer 1','Delivered',49.99)")
    assert reset_demo.main(['--yes']) == 0
    assert _status('BO-100001') == 'Order Placed'
    with connect() as c:
        assert c.execute("SELECT count(*) AS n FROM orders WHERE id='ORD-1001'").fetchone()['n'] == 0
