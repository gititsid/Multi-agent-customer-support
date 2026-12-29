"""Replies for a signed-in customer: the name on their account reaches the reply prompt, and general replies search the
knowledge base only for questions about BareONN or its products, so small talk never ends with Sources."""
from app.agents.router import RouterDecision
from app.db import connect
from tests.demo_data import AARAV, MEERA, sign_in
from tests.fakes import add_kb_chunk

NAME_LINE = 'Signed-in customer: Aarav Mehta (the name on their BareONN account)'


def test_the_signed_in_name_reaches_the_reply_prompt(ask, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='general'))
    ask('do you know my name', customer=AARAV)
    assert NAME_LINE in fakes.llm.calls_for(None)[-1].user


def test_a_guest_reply_prompt_has_no_name(ask, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='general'))
    ask('do you know my name')
    assert 'Signed-in customer' not in fakes.llm.calls_for(None)[-1].user


def test_the_name_comes_from_the_sign_in_cookie_with_no_query(client, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='general'))
    sign_in(client, MEERA)
    client.post('/api/chat', json={'question': 'do you know my name?'})
    assert 'Signed-in customer: Meera Joshi (the name on their BareONN account)' in fakes.llm.calls_for(None)[-1].user


def test_a_name_question_with_a_policy_topic_makes_no_search_and_has_no_sources(ask, fakes):
    add_kb_chunk(fakes.index, 'verification#0000', 'Live agents are available Monday to Saturday.', 'verification',
                 title='BareONN Customer Verification & Human Escalation Policy',
                 section='1. Purpose & Support Operating Hours')
    fakes.llm.structured(RouterDecision, RouterDecision(intent='general', topic='verification'))
    fakes.llm.reply('You are signed in as Aarav Mehta.')
    state = ask('do you know my name', customer=AARAV)
    assert state.values['answer'] == 'You are signed in as Aarav Mehta.'
    assert not [c for c in fakes.index.calls if c[0] == 'query'] and fakes.gemini.calls == []
    with connect() as c:
        detail = c.execute("SELECT detail FROM events WHERE kind='knowledge_agent'").fetchone()['detail']
    assert (detail['searched'], detail['passages']) == (False, [])


def test_a_general_question_about_products_still_searches(ask, fakes):
    add_kb_chunk(fakes.index, 'product#0000', 'The Gentle Face Wash suits oily skin.', 'product',
                 title='BareONN Product Usage, Ingredients & Skin Sensitivity Policy', section='2. Product Reference Guide')
    fakes.llm.structured(RouterDecision, RouterDecision(intent='general', topic='product'))
    fakes.llm.reply('Try the Gentle Face Wash.')
    answer = ask('any tips for oily skin?').values['answer']
    assert answer.endswith('Sources:\nBareONN Product Usage, Ingredients & Skin Sensitivity Policy\n'
                           '  §2. Product Reference Guide')