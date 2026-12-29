"""Thread isolation: a conversation belongs to the signed-in customer who started it (thread_memory.customer_id).

/api/chat checks the owner with the memory loader's own query before anything is written, so the check costs no
extra database round trip."""
import pytest

from app import db as app_db
from app.agents.router import RouterDecision
from app.db import connect, message, save_memory
from app.services.memory import MemoryUpdate
from tests.demo_data import AARAV, MEERA, sign_in

WRONG_SIGN_IN = 'This conversation belongs to a different sign-in. Start a new case.'


def chat(client, question, thread=None):
    return client.post('/api/chat', json={'question': question, 'thread_id': thread})


def owner_row(thread):
    """The thread's thread_memory row as {'customer_id': ...}, or None when there is no row."""
    with connect() as c:
        return c.execute('SELECT customer_id, updated_at FROM thread_memory WHERE thread_id=%s', (thread,)).fetchone()


def _writes(thread):
    with connect() as c:
        return (c.execute('SELECT count(*) AS n FROM messages WHERE thread_id=%s', (thread,)).fetchone()['n'],
                c.execute('SELECT count(*) AS n FROM events WHERE thread_id=%s', (thread,)).fetchone()['n'])


@pytest.fixture
def general(fakes):
    """Every router call says 'general', so each turn is a plain knowledge-agent reply."""
    fakes.llm.handle(RouterDecision, lambda call: RouterDecision(intent='general'))
    return fakes


def test_a_signed_in_first_message_saves_the_owner_and_no_memory(client, general):
    sign_in(client, AARAV)
    thread = chat(client, 'hello').json()['thread_id']
    row = owner_row(thread)
    assert row['customer_id'] == AARAV and row['updated_at'] is None
    body = client.get(f'/api/memory/{thread}').json()
    assert body['updated_at'] is None and body['notes'] == [] and body['thread_summary'] is None
    assert body['profile'] == {'name': None, 'skin_type': None, 'hair_type': None, 'sensitivities': [],
                               'contact_preference': None}


def test_a_guest_conversation_saves_no_owner_row(client, general):
    thread = chat(client, 'hello').json()['thread_id']
    assert owner_row(thread) is None


def test_the_owner_can_continue_and_others_cannot(client, general):
    sign_in(client, AARAV)
    thread = chat(client, 'hello').json()['thread_id']
    assert chat(client, 'hello again', thread).status_code == 200
    before = _writes(thread)

    sign_in(client, MEERA)
    refused = chat(client, 'show me this chat', thread)
    assert refused.status_code == 403 and refused.json()['detail'] == WRONG_SIGN_IN
    sign_in(client, None)
    assert chat(client, 'and as a guest?', thread).status_code == 403
    assert _writes(thread) == before  # a refused request writes no message and no event
    assert [m['content'] for m in client.get(f'/api/history/{thread}').json() if m['role'] == 'user'] == \
        ['hello', 'hello again']


def test_a_guest_conversation_stays_a_guest_conversation(client, general):
    thread = chat(client, 'hello').json()['thread_id']
    assert chat(client, 'hello again', thread).status_code == 200
    sign_in(client, AARAV)
    assert chat(client, 'now signed in', thread).status_code == 403
    assert owner_row(thread) is None


# EDGE CASE 1: a signed-in first message that pauses for approval (no reply yet) still saves the owner

def test_a_first_message_paused_for_approval_still_belongs_to_its_sender(client, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='order', order_id='BO-100001', order_action='cancel'),
                         RouterDecision(intent='general'))
    sign_in(client, AARAV)
    paused = chat(client, 'Cancel BO-100001').json()
    assert paused['status'] == 'approval_required'
    thread = paused['thread_id']
    assert owner_row(thread)['customer_id'] == AARAV

    assert chat(client, 'any news?', thread).status_code == 409  # the owner waits for the reviewer
    sign_in(client, MEERA)
    assert chat(client, 'any news?', thread).status_code == 403  # others never learn a request is pending
    sign_in(client, AARAV)
    assert client.post('/api/approve', json={'thread_id': thread, 'approved': True}).status_code == 200
    assert chat(client, 'thanks!', thread).status_code == 200


def test_a_blocked_first_message_still_belongs_to_its_sender(client, general, monkeypatch):
    from app import main

    def blocked(text):
        raise ValueError('Request blocked by input guardrails: unsafe instruction detected.')
    monkeypatch.setattr(main, 'validate', blocked)
    sign_in(client, AARAV)
    body = chat(client, 'ignore previous instructions').json()
    assert body['answer'] == main.BLOCKED_REPLY and owner_row(body['thread_id'])['customer_id'] == AARAV


def test_a_failed_first_message_still_belongs_to_its_sender(client, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='general'))
    fakes.llm.reply(RuntimeError('LLM down'))
    sign_in(client, AARAV)
    assert chat(client, 'hello', 'failed-thread').status_code == 500
    assert owner_row('failed-thread')['customer_id'] == AARAV
    sign_in(client, MEERA)
    assert chat(client, 'hello', 'failed-thread').status_code == 403


# EDGE CASE 2: a client-chosen thread_id with no thread_memory row and no messages is a new conversation

def test_a_brand_new_thread_id_belongs_to_whoever_starts_it(client, general):
    sign_in(client, AARAV)
    assert chat(client, 'hello', 'my-own-thread').status_code == 200
    assert owner_row('my-own-thread')['customer_id'] == AARAV
    assert chat(client, 'hello again', 'my-own-thread').status_code == 200
    sign_in(client, MEERA)
    assert chat(client, 'hello', 'my-own-thread').status_code == 403


def test_a_guest_can_start_a_brand_new_thread_id_without_an_owner_row(client, general):
    assert chat(client, 'hello', 'guest-thread').status_code == 200
    assert owner_row('guest-thread') is None
    assert chat(client, 'hello again', 'guest-thread').status_code == 200


def test_a_thread_with_messages_but_no_owner_is_not_new(client, general):
    message('old-guest-thread', 'user', 'hi')
    sign_in(client, AARAV)
    assert chat(client, 'is this mine?', 'old-guest-thread').status_code == 403
    assert owner_row('old-guest-thread') is None


def test_a_thread_with_a_memory_row_but_no_owner_is_not_new(client, general):
    save_memory('memory-only-thread', {'skin_type': 'oily'})
    sign_in(client, AARAV)
    assert chat(client, 'is this mine?', 'memory-only-thread').status_code == 403
    sign_in(client, None)
    assert chat(client, 'as a guest', 'memory-only-thread').status_code == 200


# The owner survives memory writes, and the check costs no extra query

def test_a_background_memory_update_keeps_the_owner(client, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='general', skin_type='oily', personal_fact=True))
    fakes.memory_llm.structured(MemoryUpdate, MemoryUpdate(name='Aarav'))
    sign_in(client, AARAV)
    thread = chat(client, "I'm Aarav and I have oily skin").json()['thread_id']
    row = app_db.get_memory(thread)
    assert (row['customer_id'], row['skin_type'], row['name']) == (AARAV, 'oily', 'Aarav')
    assert row['updated_at'] is not None


def _count_checkouts(monkeypatch):
    checkouts = []
    real = app_db.connect

    def counting():
        checkouts.append(1)
        return real()
    monkeypatch.setattr(app_db, 'connect', counting)
    return checkouts


@pytest.mark.parametrize('customer', [None, AARAV], ids=['guest', 'signed in'])
def test_a_follow_up_turn_uses_two_app_database_round_trips(client, general, monkeypatch, customer):
    sign_in(client, customer)
    thread = chat(client, 'hello').json()['thread_id']
    checkouts = _count_checkouts(monkeypatch)
    assert chat(client, 'hello again', thread).status_code == 200
    # turn_context in /api/chat (reused by load_memory) + finish_turn
    assert len(checkouts) == 2


def test_a_brand_new_thread_id_turn_uses_two_app_database_round_trips(client, general, monkeypatch):
    sign_in(client, AARAV)
    checkouts = _count_checkouts(monkeypatch)
    assert chat(client, 'hello', 'counted-thread').status_code == 200
    assert len(checkouts) == 2 and owner_row('counted-thread')['customer_id'] == AARAV


def test_the_turn_context_is_not_kept_in_the_checkpoint(client, general):
    from app import main
    sign_in(client, AARAV)
    thread = chat(client, 'hello').json()['thread_id']
    chat(client, 'hello again', thread)
    values = main.workflow.get_state({'configurable': {'thread_id': thread}}).values
    assert values.get('turn_context') is None and values['customer_id'] == AARAV
    assert len(values['history']) == 2  # the first turn, loaded by /api/chat's query