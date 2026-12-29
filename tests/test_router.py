import pytest

from app.agents.router import RouterDecision, route
from app.db import connect
from tests.fakes import add_kb_chunk


def events(thread, kind):
    with connect() as c:
        return [r['detail'] for r in c.execute(
            'SELECT detail FROM events WHERE thread_id=%s AND kind=%s ORDER BY created_at', (thread, kind))]


@pytest.mark.parametrize('intent,node', [
    ('product', 'knowledge_agent'), ('policy', 'knowledge_agent'), ('general', 'knowledge_agent'),
    ('order', 'order_agent'), ('returns', 'returns_agent'), ('escalation', 'escalation_agent')])
def test_route_maps_each_intent_to_an_agent(intent, node):
    assert route({'intent': intent}) == node


def test_router_falls_back_to_general_when_the_llm_fails(ask, fakes):
    fakes.llm.structured(RouterDecision, RuntimeError('provider down'))
    fakes.llm.reply('Hello! How can I help?')
    state = ask('hi there')
    assert state.values['intent'] == 'general'
    assert state.values['answer'] == 'Hello! How can I help?'
    assert events('thread-1', 'router_fallback')[0]['error_type'] == 'RuntimeError'


def test_order_id_carries_over_to_a_follow_up_turn(ask, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='order', order_id='BO-100004', order_action='status'),
                         RouterDecision(intent='order', order_action='status', same_order=True))
    ask('Where is BO-100004?')
    state = ask('has it shipped yet?')
    assert state.values['order_id'] == 'BO-100004'
    assert state.values['answer'].startswith('Order BO-100004')


def test_an_order_id_in_the_message_replaces_the_previous_one(ask, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='order', order_action='status'),
                         RouterDecision(intent='order', order_action='status'))
    ask('Where is BO-100004?')
    assert ask('what about bo 100005?').values['order_id'] == 'BO-100005'


def test_router_ignores_an_order_id_nobody_mentioned(ask, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='order', order_id='BO-999999', order_action='status'))
    state = ask('where is my order?')
    assert state.values['order_id'] == ''
    assert 'order ID' in state.values['answer']


def test_router_sees_history_but_not_the_question_twice(ask, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='general'), RouterDecision(intent='general'))
    ask('hi, I am Sid')
    ask('what is my name?')
    router_input = fakes.llm.calls_for(RouterDecision)[-1].user
    assert 'customer: hi, I am Sid' in router_input and 'assistant: Fake answer.' in router_input
    assert router_input.count('what is my name?') == 1


def test_product_questions_use_the_product_prompt_and_search_every_topic(ask, fakes):
    add_kb_chunk(fakes.index, 'product#0000', 'Gentle Face Wash suits normal, oily and combination skin.', 'product',
                 title='BareONN Product Usage, Ingredients & Skin Sensitivity Policy', section='2. Product Reference Guide')
    fakes.llm.structured(RouterDecision, RouterDecision(intent='product', topic='none'))
    fakes.llm.reply('Yes, it suits oily skin.')

    state = ask('Is the face wash okay for oily skin?')

    assert ('query', 'kb-v1', None) in fakes.index.calls
    assert 'not a doctor' in fakes.llm.calls[-1].system
    assert state.values['answer'] == ('Yes, it suits oily skin.\n\nSources:\nBareONN Product Usage, Ingredients & '
                                      'Skin Sensitivity Policy\n  §2. Product Reference Guide')


def test_general_chat_without_a_topic_skips_retrieval(ask, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='general', topic='none'))
    state = ask('thanks!')
    assert not [c for c in fakes.index.calls if c[:2] == ('query', 'kb-v1')]
    assert 'Sources:' not in state.values['answer']


def test_general_questions_about_bareonn_use_company_passages(ask, fakes):
    add_kb_chunk(fakes.index, 'company#0000', 'BareONN is a men’s self-care brand based in Mumbai.', 'company',
                 title='BareONN Company Profile', section='1. About BareONN')
    fakes.llm.structured(RouterDecision, RouterDecision(intent='general', topic='company'))
    fakes.llm.reply('BareONN is a Mumbai-based men’s self-care brand.')
    state = ask('who are you guys?')
    assert 'based in Mumbai' in fakes.llm.calls[-1].user
    assert state.values['answer'].endswith('Sources:\nBareONN Company Profile\n  §1. About BareONN')


def test_escalation_replies_with_contact_details(ask, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='escalation', escalation_reason='wants_human'))
    state = ask('I want to talk to a person')
    assert '+91-99999-99999' in state.values['answer'] and 'support@bareonn.in' in state.values['answer']
