import pytest

from app import db


def _pid():
    with db.connect() as c:
        return c.execute('SELECT pg_backend_pid() AS pid').fetchone()['pid']


def test_consecutive_checkouts_reuse_an_open_connection(db_ready):
    db.close_pool()
    db.open_pool(min_size=1)
    assert _pid() == _pid()


def test_connections_are_autocommit(db_ready):
    with db.connect() as c:
        assert c.autocommit is True


def test_pool_is_recreated_when_the_database_url_changes(db_ready, monkeypatch):
    first = db.pool()
    monkeypatch.setattr(db.settings, 'database_url', db.settings.database_url + '?application_name=other')
    assert db.pool() is not first


def test_a_failing_apply_rolls_back_the_whole_decision(db_ready, monkeypatch):
    request_id = db.record_action_request('t1', 'BO-100001', 'cancel', 299.0, {'resolution': 'pre_dispatch_cancel'})

    def half_done(c, req, order):
        c.execute("UPDATE orders SET status='Cancelled' WHERE id=%s", (order['id'],))
        raise RuntimeError('crashed half way')

    monkeypatch.setitem(db._APPLY, 'cancel', half_done)
    with pytest.raises(RuntimeError):
        db.decide_action_request(request_id, True)
    assert db.get_order('BO-100001')['status'] == 'Order Placed'
    with db.connect() as c:
        assert c.execute('SELECT decision FROM action_requests WHERE id=%s', (request_id,)).fetchone()['decision'] == 'pending'


def test_reset_seeds_inside_one_transaction(db_ready):
    from scripts import reset_demo
    assert reset_demo.main(['--yes']) == 0
    assert db.get_order('BO-100013')['status'] == 'Lost in transit'
