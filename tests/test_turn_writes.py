from app import db as app_db
from app.agents.router import RouterDecision
from app.db import buffer_events, connect, event, finish_turn


def _events(thread):
    with connect() as c:
        return [r['kind'] for r in c.execute('SELECT kind FROM events WHERE thread_id=%s ORDER BY created_at', (thread,))]


def test_events_are_buffered_during_a_turn_and_written_once(db):
    with buffer_events() as buffered:
        event('t1', 'first', {'n': 1})
        event('t1', 'second', {'n': 2})
        assert _events('t1') == []
    finish_turn('t1', buffered, user_msg='hello', assistant_msg='hi there')
    assert _events('t1') == ['first', 'second']
    assert app_db.history('t1') == [{'role': 'user', 'content': 'hello'}, {'role': 'assistant', 'content': 'hi there'}]


def test_events_outside_a_turn_are_written_immediately(db):
    event('t1', 'background', {})
    assert _events('t1') == ['background']


def test_finish_turn_with_nothing_to_write(db):
    finish_turn('t1', [])
    assert app_db.history('t1') == [] and _events('t1') == []


def test_a_general_turn_uses_two_app_database_round_trips(client, fakes, monkeypatch):
    checkouts = []
    real = app_db.connect

    def counting():
        checkouts.append(1)
        return real()

    monkeypatch.setattr(app_db, 'connect', counting)
    fakes.llm.structured(RouterDecision, RouterDecision(intent='general'))
    response = client.post('/api/chat', json={'question': 'hello'})
    assert response.status_code == 200
    # turn_context + finish_turn; checkpoints use their own pool, and "hello" needs no memory update.
    assert len(checkouts) == 2


def test_a_profile_choice_adds_one_background_write(client, fakes, monkeypatch):
    checkouts = []
    real = app_db.connect

    def counting():
        checkouts.append(1)
        return real()

    monkeypatch.setattr(app_db, 'connect', counting)
    fakes.llm.structured(RouterDecision, RouterDecision(intent='general', skin_type='dry'))
    client.post('/api/chat', json={'question': 'I have dry skin'})
    assert len(checkouts) == 4  # turn_context + finish_turn, then save_memory + the memory_updated event


def test_events_from_every_node_arrive_in_order(client, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='general'))
    thread = client.post('/api/chat', json={'question': 'hello'}).json()['thread_id']
    kinds = [e['kind'] for e in client.get(f'/api/events/{thread}').json()]
    assert kinds == ['memory_loaded', 'router', 'knowledge_agent']
    assert client.get(f'/api/history/{thread}').json() == [
        {'role': 'user', 'content': 'hello'}, {'role': 'assistant', 'content': 'Fake answer.'}]


def test_a_failed_turn_still_records_the_question_and_the_error(client, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='general'))
    fakes.llm.reply(RuntimeError('LLM down'))
    response = client.post('/api/chat', json={'question': 'hello', 'thread_id': 'broken-thread'})
    assert response.status_code == 500
    assert client.get('/api/history/broken-thread').json() == [{'role': 'user', 'content': 'hello'}]
    assert _events('broken-thread')[-1] == 'error'


def test_the_router_sees_earlier_turns_but_not_the_current_question_twice(client, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='general'), RouterDecision(intent='general'))
    thread = client.post('/api/chat', json={'question': 'hi, I am Sid'}).json()['thread_id']
    client.post('/api/chat', json={'question': 'what is my name?', 'thread_id': thread})
    router_input = fakes.llm.calls_for(RouterDecision)[-1].user
    assert 'customer: hi, I am Sid' in router_input and router_input.count('what is my name?') == 1
