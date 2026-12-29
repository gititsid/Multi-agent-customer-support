"""Thread memory in Postgres: the profile row, router-gated updates, extraction by the memory model, and how
memory reaches the prompts."""
import pytest
from app.agents.router import RouterDecision
from app.db import connect, get_memory, save_memory
from app.services.memory import MAX_NOTES, MemoryUpdate, memory_job, profile_text, update_memory
from tests.demo_data import AARAV, sign_in

KB_NAMESPACE = 'kb-v1'


def _events(thread, kind):
    with connect() as c:
        return [r['detail'] for r in c.execute('SELECT detail FROM events WHERE thread_id=%s AND kind=%s ORDER BY created_at',
                                               (thread, kind))]


def extract(thread, user_msg, answer, **kwargs):
    """A background update after a turn where the router saw a personal fact."""
    return update_memory(thread, user_msg, answer, personal_fact=True, **kwargs)


# save_memory

def test_save_memory_writes_only_the_given_columns(db):
    save_memory('t1', {'name': 'Sid', 'notes': ['Customer is allergic to menthol.']})
    save_memory('t1', {'skin_type': 'oily'})
    row = get_memory('t1')
    assert (row['name'], row['skin_type'], row['notes']) == ('Sid', 'oily', ['Customer is allergic to menthol.'])
    assert row['customer_id'] is None and row['sensitivities'] == []


def test_save_memory_none_clears_a_column(db):
    save_memory('t1', {'name': 'Sid', 'sensitivities': ['fragrance'], 'notes': ['A note.']})
    save_memory('t1', {'name': None, 'sensitivities': None, 'notes': None})
    row = get_memory('t1')
    assert (row['name'], row['sensitivities'], row['notes']) == (None, [], [])


def test_save_memory_leaves_other_threads_alone(db):
    save_memory('t1', {'name': 'Sid'})
    save_memory('t2', {'name': 'Priya'})
    save_memory('t1', {'name': None})
    assert get_memory('t2')['name'] == 'Priya' and get_memory('t1')['name'] is None


def test_save_memory_rejects_unknown_columns(db):
    with pytest.raises(ValueError):
        save_memory('t1', {'customer_id': 'c-1'})
    with pytest.raises(ValueError):
        save_memory('t1', {'name; DROP TABLE orders': 'x'})
    with pytest.raises(ValueError):
        save_memory('t1', {'sensitivities': []}, add_sensitivity='fragrance')
    assert get_memory('t1') is None


def test_save_memory_with_nothing_to_save_writes_nothing(db):
    assert save_memory('t1', {}) is None
    assert get_memory('t1') is None


def test_add_sensitivity_appends_once(db):
    save_memory('t1', {}, add_sensitivity='sensitive_skin')
    save_memory('t1', {'skin_type': 'dry'}, add_sensitivity='fragrance')
    save_memory('t1', {}, add_sensitivity='sensitive_skin')
    row = get_memory('t1')
    assert (row['skin_type'], row['sensitivities']) == ('dry', ['sensitive_skin', 'fragrance'])


# Extraction by the memory model

def test_name_and_notes_are_saved(db, fakes):
    fakes.memory_llm.structured(MemoryUpdate, MemoryUpdate(name='Sid', notes=['Customer is allergic to menthol.']))
    detail = extract('t1', "Hi, I'm Sid and I'm allergic to menthol", 'Hi Sid!')
    assert detail == {'fields': ['name', 'notes'], 'notes': 1, 'llm': True, 'summary': False}
    row = get_memory('t1')
    assert (row['name'], row['notes']) == ('Sid', ['Customer is allergic to menthol.'])
    assert _events('t1', 'memory_updated') == [detail]


def test_notes_are_capped_to_the_newest(db, fakes):
    notes = [f'Customer fact number {n}.' for n in range(MAX_NOTES + 3)]
    fakes.memory_llm.structured(MemoryUpdate, MemoryUpdate(notes=notes))
    extract('t1', 'lots of facts', 'ok')
    assert get_memory('t1')['notes'] == notes[-MAX_NOTES:]


def test_duplicate_notes_keep_the_newest(db, fakes):
    fakes.memory_llm.structured(MemoryUpdate, MemoryUpdate(
        notes=['Customer likes mint.', 'Customer travels often.', 'customer likes MINT.']))
    extract('t1', 'I like mint', 'ok')
    assert get_memory('t1')['notes'] == ['Customer travels often.', 'customer likes MINT.']


@pytest.mark.parametrize('note', ['Customer ordered BO-100004.', 'Customer ordered B0-100004.',
                                  'Customer phone is 98200 11223.', 'Customer email is sid@example.com.'])
def test_notes_with_order_ids_phones_or_emails_are_dropped(db, fakes, note):
    fakes.memory_llm.structured(MemoryUpdate, MemoryUpdate(notes=['Customer is allergic to menthol.', note]))
    extract('t1', 'x', 'ok')
    assert get_memory('t1')['notes'] == ['Customer is allergic to menthol.']


def test_forget_clears_a_field(db, fakes):
    save_memory('t1', {'name': 'Sid', 'skin_type': 'dry'})
    fakes.memory_llm.structured(MemoryUpdate, MemoryUpdate(forget=['skin_type']))
    assert extract('t1', 'forget my skin type', 'Done')['fields'] == ['skin_type']
    row = get_memory('t1')
    assert (row['name'], row['skin_type']) == ('Sid', None)


def test_no_change_writes_nothing(db, fakes):
    fakes.memory_llm.structured(MemoryUpdate, MemoryUpdate())
    assert extract('t1', 'hello', 'hi')['fields'] == []
    assert get_memory('t1') is None and _events('t1', 'memory_updated') == []


def test_the_memory_model_sees_the_profile_and_the_exchange(db, fakes):
    save_memory('t1', {'name': 'Sid', 'skin_type': 'dry', 'notes': ['Customer is allergic to menthol.']})
    extract('t1', 'Which moisturizer should I use?', 'Try the Daily Hydration Moisturizer.')
    [call] = fakes.memory_llm.calls_for(MemoryUpdate)
    assert 'Name: Sid' in call.user and 'Skin type: dry' in call.user
    assert '1. Customer is allergic to menthol.' in call.user
    assert 'customer: Which moisturizer should I use?' in call.user and 'assistant: Try the Daily' in call.user


def test_a_paused_turn_shows_the_approval_placeholder(db, fakes):
    extract('t1', 'return BO-100007', '')
    assert 'assistant: (waiting for human approval)' in fakes.memory_llm.calls_for(MemoryUpdate)[0].user


def test_extraction_uses_the_memory_model_not_the_chat_model(db, fakes):
    fakes.memory_llm.structured(MemoryUpdate, MemoryUpdate(name='Sid'))
    extract('t1', "I'm Sid", 'Hi Sid')
    assert len(fakes.memory_llm.calls_for(MemoryUpdate)) == 1
    assert fakes.llm.calls == []


def test_the_memory_model_needs_a_gemini_key():
    from app.services import llm
    llm.memory_model.cache_clear()
    with pytest.raises(ValueError, match='GEMINI_API_KEY'):
        llm.memory_model()


def test_extraction_failure_is_logged_and_never_raised(db, fakes):
    fakes.memory_llm.structured(MemoryUpdate, RuntimeError('LLM down'))
    assert extract('t1', 'hi', 'hello') is None
    [detail] = _events('t1', 'memory_error')
    assert detail['error_type'] == 'RuntimeError'


def test_memory_never_touches_pinecone_or_embeddings(ask, fakes):
    fakes.memory_llm.structured(MemoryUpdate, MemoryUpdate(name='Sid', notes=['Customer is allergic to menthol.']))
    extract('thread-1', "I'm Sid, allergic to menthol", 'Hi Sid', profile_update={'skin_type': 'oily'})
    fakes.llm.structured(RouterDecision, RouterDecision(intent='general'))
    ask('what do you know about me?')
    assert fakes.index.calls == [] and fakes.gemini.calls == []


# Router-gated updates

def test_router_choices_are_saved_without_the_memory_model(db, fakes):
    detail = update_memory('t1', 'I have oily skin', 'ok', profile_update={'skin_type': 'oily', 'sensitivity': 'fragrance'})
    assert detail == {'fields': ['skin_type', 'sensitivities'], 'notes': 0, 'llm': False, 'summary': False}
    row = get_memory('t1')
    assert (row['skin_type'], row['sensitivities']) == ('oily', ['fragrance'])
    assert fakes.memory_llm.calls == [] and _events('t1', 'memory_updated') == [detail]


def test_unknown_router_values_are_ignored(db, fakes):
    assert update_memory('t1', 'x', 'ok', profile_update={'skin_type': 'scaly', 'mood': 'happy'})['fields'] == []
    assert get_memory('t1') is None


def test_forget_never_clears_what_the_router_set_this_turn(db, fakes):
    save_memory('t1', {'skin_type': 'dry', 'name': 'Sid'})
    fakes.memory_llm.structured(MemoryUpdate, MemoryUpdate(forget=['skin_type', 'name']))
    extract('t1', "My skin isn't dry, it's oily. And forget my name", 'Noted', profile_update={'skin_type': 'oily'})
    row = get_memory('t1')
    assert (row['skin_type'], row['name']) == ('oily', None)


def test_router_choices_are_saved_when_the_memory_model_fails(db, fakes):
    fakes.memory_llm.structured(MemoryUpdate, RuntimeError('LLM down'))
    assert extract('t1', "I'm Sid and I have oily skin", 'Hi', profile_update={'skin_type': 'oily'}) is None
    assert get_memory('t1')['skin_type'] == 'oily'
    assert _events('t1', 'memory_error')[0]['error_type'] == 'RuntimeError'
    assert _events('t1', 'memory_updated') == []


def test_memory_job_skips_turns_with_nothing_to_remember():
    assert memory_job(None) is None
    assert memory_job({'profile_update': {}, 'personal_fact': False, 'summary_due': False}) is None
    assert memory_job({'profile_update': {'skin_type': 'oily'}}) == {'profile_update': {'skin_type': 'oily'},
                                                                    'personal_fact': False, 'summary_due': False}
    assert memory_job({'personal_fact': True}) == {'profile_update': {}, 'personal_fact': True, 'summary_due': False}
    assert memory_job({'summary_due': True}) == {'profile_update': {}, 'personal_fact': False, 'summary_due': True}


def test_memory_job_drops_choices_the_profile_already_has():
    loaded = {'skin_type': 'oily', 'sensitivities': ['fragrance']}
    assert memory_job({'profile': loaded, 'profile_update': {'skin_type': 'oily', 'sensitivity': 'fragrance'}}) is None
    assert memory_job({'profile': loaded, 'profile_update': {'skin_type': 'dry', 'sensitivity': 'acne_prone'}}) == \
        {'profile_update': {'skin_type': 'dry', 'sensitivity': 'acne_prone'}, 'personal_fact': False, 'summary_due': False}


def _router_events(client, thread):
    return [e['detail'] for e in client.get(f'/api/events/{thread}').json() if e['kind'] == 'router']


def _memory_events(client, thread):
    return [e['kind'] for e in client.get(f'/api/events/{thread}').json() if e['kind'].startswith('memory_') and
            e['kind'] != 'memory_loaded']


def test_an_order_turn_does_no_memory_work(client, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='order', order_action='status'))
    thread = client.post('/api/chat', json={'question': 'Where is BO-100009?'}).json()['thread_id']
    assert fakes.memory_llm.calls == [] and _memory_events(client, thread) == []
    assert get_memory(thread) is None


def test_a_skin_type_is_saved_with_no_memory_model_call(client, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='product', skin_type='oily'))
    thread = client.post('/api/chat', json={'question': 'I have oily skin, which face wash?'}).json()['thread_id']
    assert get_memory(thread)['skin_type'] == 'oily' and fakes.memory_llm.calls == []
    [router] = _router_events(client, thread)
    assert router['profile_fields'] == ['skin_type'] and router['personal_fact'] is False
    assert 'oily' not in str(router)


def test_sensitivities_from_two_turns_are_both_kept_once(client, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='product', sensitivity='sensitive_skin'),
                         RouterDecision(intent='product', sensitivity='fragrance'),
                         RouterDecision(intent='product', sensitivity='sensitive_skin'))
    thread = client.post('/api/chat', json={'question': 'I have sensitive skin'}).json()['thread_id']
    client.post('/api/chat', json={'question': 'and fragrance bothers me', 'thread_id': thread})
    client.post('/api/chat', json={'question': 'my skin is sensitive, remember?', 'thread_id': thread})
    assert get_memory(thread)['sensitivities'] == ['sensitive_skin', 'fragrance']
    assert _memory_events(client, thread) == ['memory_updated', 'memory_updated']


def test_a_personal_fact_makes_one_memory_model_call(client, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='general', personal_fact=True))
    fakes.memory_llm.structured(MemoryUpdate, MemoryUpdate(name='Sid'))
    thread = client.post('/api/chat', json={'question': "Hi, I'm Sid"}).json()['thread_id']
    assert len(fakes.memory_llm.calls) == 1 and get_memory(thread)['name'] == 'Sid'


def test_a_turn_paused_for_approval_still_updates_memory(client, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='returns', return_reason='change_of_mind', opened=False,
                                                        personal_fact=True))
    fakes.memory_llm.structured(MemoryUpdate, MemoryUpdate(notes=['Customer is travelling until Friday.']))
    sign_in(client, AARAV)
    body = client.post('/api/chat', json={'question': "Return BO-100007, it's sealed. I'm travelling until Friday."}).json()
    assert body['status'] == 'approval_required'
    row = get_memory(body['thread_id'])
    assert row['notes'] == ['Customer is travelling until Friday.'] and row['customer_id'] == AARAV
    assert 'assistant: (waiting for human approval)' in fakes.memory_llm.calls[0].user


def test_a_reply_to_an_awaited_question_carries_no_profile_data(ask, fakes):
    fakes.llm.structured(RouterDecision,
                         RouterDecision(intent='order', order_id='BO-100001', order_action='modify_phone'),
                         RouterDecision(intent='order', answers_last_question=True, skin_type='oily', personal_fact=True))
    ask('I need to change the phone number on BO-100001', customer=AARAV)
    state = ask('9820011223', customer=AARAV)
    assert state.values['profile_update'] == {} and state.values['personal_fact'] is False


# Rolling thread_summary

def _seed(thread, n):
    """n earlier messages, alternating customer and assistant."""
    from app.db import message
    for i in range(n):
        message(thread, 'user' if i % 2 == 0 else 'assistant', f'earlier message {i}')


def _created_at(thread, content):
    with connect() as c:
        return c.execute('SELECT created_at FROM messages WHERE thread_id=%s AND content=%s',
                         (thread, content)).fetchone()['created_at']


def _summary_messages(call):
    return call.user.split('Messages to add to the summary (oldest first):\n', 1)[1].splitlines()


def test_a_long_chat_folds_old_messages_into_the_summary(client, fakes):
    _seed('long', 18)
    fakes.llm.structured(RouterDecision, RouterDecision(intent='general'), RouterDecision(intent='general'))
    fakes.memory_llm.structured(MemoryUpdate, MemoryUpdate(summary='Customer asked ten things.'))
    client.post('/api/chat', json={'question': 'anything new?', 'thread_id': 'long'})

    [call] = fakes.memory_llm.calls
    assert _summary_messages(call) == [f"{'customer' if i % 2 == 0 else 'assistant'}: earlier message {i}"
                                       for i in range(10)]
    assert 'Latest exchange' not in call.user and 'Current summary:\n(none)' in call.user
    row = get_memory('long')
    assert row['thread_summary'] == 'Customer asked ten things.'
    assert row['summary_upto'] == _created_at('long', 'earlier message 9')
    assert _events('long', 'memory_updated')[-1] == {'fields': [], 'notes': 0, 'llm': True, 'summary': True}

    client.post('/api/chat', json={'question': 'and now?', 'thread_id': 'long'})
    assert len(fakes.memory_llm.calls) == 1  # 10 unsummarised messages left: not due again yet


def test_a_personal_fact_also_folds_whatever_is_waiting(client, fakes):
    _seed('mid', 12)
    fakes.llm.structured(RouterDecision, RouterDecision(intent='general', personal_fact=True))
    fakes.memory_llm.structured(MemoryUpdate, MemoryUpdate(name='Sid', summary='Customer asked two things.'))
    client.post('/api/chat', json={'question': "By the way, I'm Sid", 'thread_id': 'mid'})

    [call] = fakes.memory_llm.calls
    assert len(_summary_messages(call)) == 4 and 'customer: By the way' in call.user
    row = get_memory('mid')
    assert (row['name'], row['thread_summary']) == ('Sid', 'Customer asked two things.')
    assert row['summary_upto'] == _created_at('mid', 'earlier message 3')


def test_a_short_backlog_without_a_personal_fact_waits(client, fakes):
    _seed('mid', 12)
    fakes.llm.structured(RouterDecision, RouterDecision(intent='general'))
    client.post('/api/chat', json={'question': 'ok', 'thread_id': 'mid'})
    assert fakes.memory_llm.calls == [] and get_memory('mid') is None


def test_a_summary_only_call_ignores_profile_answers(db, fakes):
    _seed('t1', 20)
    fakes.memory_llm.structured(MemoryUpdate, MemoryUpdate(summary='S.', name='Bob', notes=['Customer is Bob.'],
                                                           forget=['skin_type']))
    save_memory('t1', {'skin_type': 'dry'})
    detail = update_memory('t1', 'x', 'y', summary_due=True)
    row = get_memory('t1')
    assert (row['thread_summary'], row['name'], row['notes'], row['skin_type']) == ('S.', None, [], 'dry')
    assert detail['fields'] == [] and detail['summary'] is True


def test_a_due_summary_with_a_short_backlog_does_nothing(db, fakes):
    _seed('t1', 15)  # a turn paused for approval saves only the customer's message
    assert update_memory('t1', 'x', '', summary_due=True) == {'fields': [], 'notes': 0, 'llm': False, 'summary': False}
    assert fakes.memory_llm.calls == [] and get_memory('t1') is None


def test_an_empty_summary_answer_keeps_the_messages_waiting(db, fakes):
    _seed('t1', 20)
    fakes.memory_llm.structured(MemoryUpdate, MemoryUpdate())
    update_memory('t1', 'x', 'y', summary_due=True)
    assert get_memory('t1') is None


def test_the_summary_reaches_the_product_prompt(ask, fakes):
    from tests.fakes import add_kb_chunk
    add_kb_chunk(fakes.index, 'product#0000', 'The Beard Oil suits sensitive skin.', 'product',
                 title='BareONN Product Usage, Ingredients & Skin Sensitivity Policy', section='2. Product Reference Guide')
    save_memory('thread-1', {'thread_summary': 'Customer compared the beard oil and the beard balm.'})
    fakes.llm.structured(RouterDecision, RouterDecision(intent='product'))
    ask('which one did I like more?')
    assert 'Earlier conversation (summary):\nCustomer compared the beard oil' in fakes.llm.calls_for(None)[-1].user
    assert _events('thread-1', 'memory_loaded')[0]['has_summary'] is True


# How memory reaches the prompts and the API

def test_profile_text_lists_only_what_is_known():
    assert profile_text(None) == '(none)'
    text = profile_text({'name': 'Sid', 'sensitivities': ['sensitive_skin', 'fragrance'], 'contact_preference': 'whatsapp',
                         'notes': ['Customer is allergic to menthol.']})
    assert text == ('Name: Sid\nSensitivities: sensitive skin, fragrance\nContact preference: WhatsApp\n'
                    'Notes:\n- Customer is allergic to menthol.')


def test_the_profile_reaches_the_knowledge_agent_prompt(ask, fakes):
    save_memory('thread-1', {'name': 'Sid', 'skin_type': 'oily', 'notes': ['Customer is allergic to menthol.']})
    fakes.llm.structured(RouterDecision, RouterDecision(intent='general'))
    fakes.llm.reply('You are Sid.')
    ask('what is my name?')
    prompt = fakes.llm.calls_for(None)[-1].user
    assert 'Name: Sid' in prompt and 'Skin type: oily' in prompt and '- Customer is allergic to menthol.' in prompt


def test_memory_loaded_event_has_field_names_but_no_values(ask, fakes):
    save_memory('thread-1', {'name': 'Sid', 'skin_type': 'oily', 'notes': ['Customer is allergic to menthol.']})
    fakes.llm.structured(RouterDecision, RouterDecision(intent='general'))
    ask('hello')
    [detail] = _events('thread-1', 'memory_loaded')
    assert detail['fields'] == ['name', 'skin_type'] and detail['notes'] == 1
    assert 'Sid' not in str(detail) and 'oily' not in str(detail)


def test_chat_updates_memory_in_the_background(client, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='general', sensitivity='sensitive_skin', personal_fact=True),
                         RouterDecision(intent='product'))
    fakes.memory_llm.structured(MemoryUpdate, MemoryUpdate(name='Sid'))
    first = client.post('/api/chat', json={'question': "Hi, I'm Sid and I have sensitive skin"}).json()
    body = client.get(f"/api/memory/{first['thread_id']}").json()
    assert body['profile'] == {'name': 'Sid', 'skin_type': None, 'hair_type': None, 'sensitivities': ['sensitive_skin'],
                               'contact_preference': None}
    assert body['notes'] == [] and body['thread_summary'] is None and body['updated_at']

    client.post('/api/chat', json={'question': 'suggest a face wash', 'thread_id': first['thread_id']})
    assert all(ns == KB_NAMESPACE for _, ns, _ in fakes.index.calls)


def test_memory_endpoint_for_an_unknown_thread(client):
    body = client.get('/api/memory/nobody').json()
    assert body['notes'] == [] and body['updated_at'] is None and body['profile']['name'] is None


def test_chat_still_answers_when_memory_extraction_fails(client, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='general', personal_fact=True))
    fakes.memory_llm.structured(MemoryUpdate, RuntimeError('LLM down'))
    response = client.post('/api/chat', json={'question': "I'm Sid"})
    assert response.status_code == 200 and response.json()['answer'] == 'Fake answer.'
    assert _memory_events(client, response.json()['thread_id']) == ['memory_error']
