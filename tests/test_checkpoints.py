"""Approvals must survive an app restart even though checkpoints are written once per turn."""
from fastapi.testclient import TestClient

from app import main
from app.agents.router import RouterDecision
from app.db import get_order
from tests.demo_data import owner_of, sign_in


def _return(order_id='BO-100007'):
    return RouterDecision(intent='returns', order_id=order_id, return_reason='change_of_mind', opened=False)


def test_a_paused_approval_resumes_after_a_restart(db, fakes):
    fakes.llm.structured(RouterDecision, _return())
    with TestClient(main.app) as first:
        sign_in(first, owner_of('BO-100007'))
        paused = first.post('/api/chat', json={'question': 'Return BO-100007, sealed'}).json()
    assert paused['status'] == 'approval_required'

    with TestClient(main.app) as restarted:
        sign_in(restarted, owner_of('BO-100007'))  # a new client has an empty cookie jar
        blocked = restarted.post('/api/chat', json={'question': 'hello?', 'thread_id': paused['thread_id']})
        assert blocked.status_code == 409
        done = restarted.post('/api/approve', json={'thread_id': paused['thread_id'], 'approved': True}).json()
    assert done['status'] == 'completed' and 'approved' in done['answer']
    assert get_order('BO-100007')['refunded'] is True


def test_one_checkpoint_write_per_turn(client, fakes, monkeypatch):
    writes = []
    real = main.workflow.checkpointer.put
    monkeypatch.setattr(main.workflow.checkpointer, 'put', lambda *a, **k: writes.append(1) or real(*a, **k))
    fakes.llm.structured(RouterDecision, RouterDecision(intent='general'))
    assert client.post('/api/chat', json={'question': 'hello'}).json()['status'] == 'completed'
    assert len(writes) == 1


def test_approving_twice_is_rejected(client, fakes):
    fakes.llm.structured(RouterDecision, _return())
    sign_in(client, owner_of('BO-100007'))
    thread = client.post('/api/chat', json={'question': 'Return BO-100007, sealed'}).json()['thread_id']
    assert client.post('/api/approve', json={'thread_id': thread, 'approved': True}).status_code == 200
    assert client.post('/api/approve', json={'thread_id': thread, 'approved': True}).status_code == 409


def test_follow_up_turn_keeps_the_order_id(client, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='order', order_id='BO-100004', order_action='status'),
                         RouterDecision(intent='order', order_action='status', same_order=True))
    thread = client.post('/api/chat', json={'question': 'Where is BO-100004?'}).json()['thread_id']
    again = client.post('/api/chat', json={'question': 'has it shipped?', 'thread_id': thread}).json()
    assert again['answer'].startswith('Order BO-100004')
