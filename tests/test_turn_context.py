from app import db as app_db
from app.agents.router import RouterDecision
from app.db import message, save_memory, turn_context


def test_turn_context_returns_the_memory_row_and_recent_history_in_order(db):
    save_memory('t1', {'name': 'Sid', 'skin_type': 'dry', 'notes': ['Customer is allergic to menthol.']})
    for n in range(12):
        message('t1', 'user' if n % 2 == 0 else 'assistant', f'message {n}')
    message('t2', 'user', 'other thread')

    ctx = turn_context('t1', history_limit=10)

    assert ctx['memory'] == {'name': 'Sid', 'skin_type': 'dry', 'hair_type': None, 'sensitivities': [],
                             'contact_preference': None, 'notes': ['Customer is allergic to menthol.'],
                             'thread_summary': None}
    assert [m['content'] for m in ctx['history']] == [f'message {n}' for n in range(2, 12)]
    assert ctx['history'][0] == {'role': 'user', 'content': 'message 2'}


def test_turn_context_for_an_empty_thread(db):
    assert turn_context('nobody') == {'memory': None, 'history': [], 'unsummarised': 0, 'owner': None}


def _created(thread):
    with app_db.connect() as c:
        return [r['created_at'] for r in c.execute('SELECT created_at FROM messages WHERE thread_id=%s ORDER BY created_at',
                                                   (thread,))]


def test_unsummarised_counts_messages_after_summary_upto(db):
    for n in range(5):
        message('t1', 'user', f'message {n}')
    message('t2', 'user', 'other thread')
    assert turn_context('t1')['unsummarised'] == 5
    save_memory('t1', {'thread_summary': 'Earlier: three messages.', 'summary_upto': _created('t1')[2]})
    ctx = turn_context('t1')
    assert ctx['unsummarised'] == 2 and ctx['memory']['thread_summary'] == 'Earlier: three messages.'


def test_memory_for_update_returns_the_backlog_outside_the_recent_window(db):
    for n in range(14):
        message('t1', 'user', f'message {n}')
    row, backlog = app_db.memory_for_update('t1', keep=10)
    assert row is None and [m['content'] for m in backlog] == [f'message {n}' for n in range(4)]
    save_memory('t1', {'summary_upto': backlog[1]['created_at']})
    _, backlog = app_db.memory_for_update('t1', keep=10)
    assert [m['content'] for m in backlog] == ['message 2', 'message 3']


def test_a_turn_never_calls_history_or_get_memory_directly(ask, fakes, monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError('turn context should be loaded in one query')
    monkeypatch.setattr(app_db, 'history', boom)
    monkeypatch.setattr(app_db, 'get_memory', boom)
    fakes.llm.structured(RouterDecision, RouterDecision(intent='general'), RouterDecision(intent='general'))
    ask('hi, I am Sid')
    ask('what is my name?')
    assert 'customer: hi, I am Sid' in fakes.llm.calls_for(RouterDecision)[-1].user
    assert 'hi, I am Sid' in fakes.llm.calls_for(None)[-1].user
