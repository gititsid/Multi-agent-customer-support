from app import db as app_db
from app.agents.router import RouterDecision
from app.db import add_memory, message, turn_context


def test_turn_context_returns_memories_and_recent_history_in_order(db):
    add_memory('t1', 'Customer has dry skin.')
    add_memory('t1', "Customer's name is Sid.")
    for n in range(12):
        message('t1', 'user' if n % 2 == 0 else 'assistant', f'message {n}')
    message('t2', 'user', 'other thread')

    ctx = turn_context('t1', history_limit=10)

    assert [m['content'] for m in ctx['memories']] == ['Customer has dry skin.', "Customer's name is Sid."]
    assert set(ctx['memories'][0]) == {'id', 'content'}
    assert [m['content'] for m in ctx['history']] == [f'message {n}' for n in range(2, 12)]
    assert ctx['history'][0] == {'role': 'user', 'content': 'message 2'}


def test_turn_context_for_an_empty_thread(db):
    assert turn_context('nobody') == {'memories': [], 'history': []}


def test_a_turn_never_calls_history_or_memories_directly(ask, fakes, monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError('turn context should be loaded in one query')
    monkeypatch.setattr(app_db, 'history', boom)
    monkeypatch.setattr(app_db, 'memories', boom)
    fakes.llm.structured(RouterDecision, RouterDecision(intent='general'), RouterDecision(intent='general'))
    ask('hi, I am Sid')
    ask('what is my name?')
    assert 'customer: hi, I am Sid' in fakes.llm.calls_for(RouterDecision)[-1].user
    assert 'hi, I am Sid' in fakes.llm.calls_for(None)[-1].user
