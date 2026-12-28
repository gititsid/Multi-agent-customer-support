"""Follow-ups the router flags (needs_rewrite) are rewritten into a standalone search query before embedding.
The answer prompt still gets the customer's own message, and a failed rewrite searches with that message."""
import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.agents import graph as graph_module
from app.agents import prompts
from app.agents.nodes import knowledge
from app.agents.router import RouterDecision
from app.config import settings
from app.db import buffer_events
from tests.fakes import add_kb_chunk

PRICE_TABLE = '|Body|BareONN Refreshing Body Wash|250 ml|₹299|\n|Face|BareONN Gentle Face Wash|100 ml|₹249|'
HISTORY = [{'role': 'user', 'content': 'Tell me about the Refreshing Body Wash'},
           {'role': 'assistant', 'content': 'It is a gentle daily body wash for men.'}]
REWRITTEN = 'price of the BareONN Refreshing Body Wash'


@pytest.fixture
def kb(fakes):
    add_kb_chunk(fakes.index, 'company#0003', PRICE_TABLE, 'company', title='BareONN Company Profile',
                 section='4. Product Range')
    return fakes


@pytest.fixture
def logged(monkeypatch):
    events = []
    monkeypatch.setattr(knowledge, 'event', lambda tid, kind, detail: events.append((kind, detail)))
    return events


def _turn(question='how much is it?', needs_rewrite=True, history=HISTORY, intent='product'):
    return {'question': question, 'thread_id': 't', 'intent': intent, 'topic': 'none',
            'needs_rewrite': needs_rewrite, 'history': list(history), 'profile': {}}


def _embedded(fakes):
    return [text for call in fakes.gemini.calls for text in call['texts']]


def _detail(logged, kind='knowledge_agent'):
    return [d for k, d in logged if k == kind]


def test_a_follow_up_is_embedded_as_the_rewritten_query(kb, logged):
    kb.rewrite_llm.reply(REWRITTEN)
    out = knowledge.knowledge_agent(_turn())
    assert _embedded(kb) == [REWRITTEN]
    [call] = kb.rewrite_llm.calls
    assert call.system == prompts.REWRITE
    assert 'customer: Tell me about the Refreshing Body Wash' in call.user
    assert call.user.endswith('Latest customer message:\nhow much is it?')
    answer_prompt = kb.llm.calls[-1].user
    assert answer_prompt.endswith('Customer question:\nhow much is it?') and REWRITTEN not in answer_prompt
    assert '₹299' in answer_prompt and out['answer'].endswith('Sources:\nBareONN Company Profile\n  §4. Product Range')


def test_the_rewrite_sees_only_the_last_six_messages(kb, logged):
    history = [{'role': 'user' if i % 2 == 0 else 'assistant', 'content': f'earlier message {i}'} for i in range(8)]
    knowledge.knowledge_agent(_turn(history=history))
    [call] = kb.rewrite_llm.calls
    assert [f'earlier message {i}' in call.user for i in range(8)] == [False, False] + [True] * 6


@pytest.mark.parametrize('turn', [_turn(needs_rewrite=False), _turn(history=[])], ids=['not a follow-up', 'no history'])
def test_the_message_is_embedded_as_written_unless_it_is_a_follow_up(turn, kb, logged):
    knowledge.knowledge_agent(turn)
    assert not kb.rewrite_llm.calls and _embedded(kb) == ['how much is it?']
    assert _detail(logged)[0]['query_rewritten'] is False


def test_small_talk_is_neither_rewritten_nor_searched(kb, logged):
    knowledge.knowledge_agent(_turn('thanks!', intent='general'))
    assert not kb.rewrite_llm.calls and not kb.gemini.calls


def test_quotes_and_line_breaks_are_stripped_from_the_rewrite(kb, logged):
    kb.rewrite_llm.reply(f'"{REWRITTEN}"\n')
    knowledge.knowledge_agent(_turn())
    assert _embedded(kb) == [REWRITTEN]


@pytest.mark.parametrize('reply,error_type', [(RuntimeError('quota exceeded'), 'RuntimeError'), (' \n', 'empty_rewrite')],
                         ids=['error', 'empty'])
def test_a_failed_rewrite_searches_with_the_message(reply, error_type, kb, logged):
    kb.rewrite_llm.reply(reply)
    out = knowledge.knowledge_agent(_turn())
    assert _embedded(kb) == ['how much is it?'] and out['passages']
    assert [d['error_type'] for d in _detail(logged, 'query_rewrite_fallback')] == [error_type]
    [detail] = _detail(logged)
    assert (detail['needs_rewrite'], detail['query_rewritten']) == (True, False)


@pytest.mark.parametrize('capture,expected', [(False, None), (True, REWRITTEN)], ids=['capture off', 'capture on'])
def test_the_search_query_is_logged_only_with_content_capture(capture, expected, kb, logged, monkeypatch):
    monkeypatch.setattr(settings, 'rius_capture_content', capture)
    kb.rewrite_llm.reply(REWRITTEN)
    knowledge.knowledge_agent(_turn())
    [detail] = _detail(logged)
    assert (detail['needs_rewrite'], detail['query_rewritten']) == (True, True)
    assert detail.get('search_query') == expected


def test_the_router_flag_reaches_knowledge_agent_through_the_graph(kb, monkeypatch):
    """needs_rewrite has to be a State key for LangGraph to pass it from the router to knowledge_agent.
    load_memory is replaced, so this runs without Postgres."""
    monkeypatch.setattr(graph_module, 'load_memory',
                        lambda s: {'profile': {}, 'history': list(HISTORY), 'summary_due': False})
    kb.llm.structured(RouterDecision, RouterDecision(intent='product', needs_rewrite=True))
    kb.rewrite_llm.reply(REWRITTEN)
    app = graph_module.build(InMemorySaver())
    with buffer_events() as events:
        state = app.invoke({'question': 'how much is it?', 'thread_id': 't'}, config={'configurable': {'thread_id': 't'}})
    assert state['needs_rewrite'] is True and _embedded(kb) == [REWRITTEN]
    assert [kind for _, kind, _, _ in events] == ['router', 'knowledge_agent']
