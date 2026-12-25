"""What the knowledge agent's answer prompt sees of the conversation: product and policy answers get the last
few messages to resolve "it" or "that one"; general replies get the whole loaded window."""
import pytest
from app.agents.router import RouterDecision
from app.db import message
from tests.fakes import add_kb_chunk


def _seed_history(thread, n):
    for i in range(n):
        message(thread, 'user' if i % 2 == 0 else 'assistant', f'earlier message {i}')


def _conversation_block(prompt):
    return prompt.split('Recent conversation (oldest first):\n', 1)[1].split('\n\n', 1)[0]


@pytest.fixture
def kb(fakes):
    add_kb_chunk(fakes.index, 'product#0000', 'The Beard Oil suits sensitive skin; patch test first.', 'product',
                 title='BareONN Product Usage, Ingredients & Skin Sensitivity Policy', section='2. Product Reference Guide')
    add_kb_chunk(fakes.index, 'returns#0000', 'Standard returns are accepted within 7 calendar days of delivery.', 'returns')


@pytest.mark.parametrize('decision', [RouterDecision(intent='product'), RouterDecision(intent='policy', topic='returns')])
def test_product_and_policy_answers_see_the_last_six_messages(ask, fakes, kb, decision):
    _seed_history('thread-1', 8)
    fakes.llm.structured(RouterDecision, decision)
    ask('Is it OK for sensitive skin?')
    block = _conversation_block(fakes.llm.calls_for(None)[-1].user)
    assert block.splitlines() == [f"{'customer' if i % 2 == 0 else 'assistant'}: earlier message {i}" for i in range(2, 8)]


def test_general_replies_see_every_loaded_message(ask, fakes):
    _seed_history('thread-1', 8)
    fakes.llm.structured(RouterDecision, RouterDecision(intent='general'))
    ask('what did I ask before?')
    assert len(_conversation_block(fakes.llm.calls_for(None)[-1].user).splitlines()) == 8


def test_general_replies_see_at_most_ten_messages(ask, fakes):
    _seed_history('thread-1', 14)
    fakes.llm.structured(RouterDecision, RouterDecision(intent='general'))
    ask('what did I ask before?')
    lines = _conversation_block(fakes.llm.calls_for(None)[-1].user).splitlines()
    assert len(lines) == 10 and lines[0].endswith('earlier message 4')


def test_a_first_turn_shows_no_conversation(ask, fakes, kb):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='product'))
    ask('Tell me about the beard oil')
    assert _conversation_block(fakes.llm.calls_for(None)[-1].user) == '(none)'


def test_a_follow_up_product_question_sees_the_previous_exchange(ask, fakes, kb):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='product'), RouterDecision(intent='product'))
    fakes.llm.reply('The Beard Oil softens beard hair.', 'Yes, after a patch test.')
    ask('Tell me about the beard oil')
    ask('Is it OK for sensitive skin?')
    block = _conversation_block(fakes.llm.calls_for(None)[-1].user)
    assert 'customer: Tell me about the beard oil' in block and 'assistant: The Beard Oil softens beard hair.' in block
