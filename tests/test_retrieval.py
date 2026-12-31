import time

import pytest

from app.agents.nodes import knowledge
from app.services import vectorstore
from app.services.vectorstore import search_knowledge
from tests.fakes import add_kb_chunk

PRICE_TABLE = ('|Category|Product|Size|Price|\n|---|---|---|---|\n|Face|BareONN Gentle Face Wash|100 ml|₹249|\n'
               '|Body|BareONN Refreshing Body Wash|250 ml|₹299|')


@pytest.fixture
def kb(fakes):
    add_kb_chunk(fakes.index, 'returns#0000', 'Standard returns are accepted within 7 calendar days of delivery.', 'returns')
    add_kb_chunk(fakes.index, 'shipping#0000', 'Free prepaid shipping on orders of 499 and above.', 'shipping',
                 title='BareONN Shipping, Delivery & Transit Damage Policy', section='3. Shipping Fees')
    return fakes


def test_search_is_one_unfiltered_query_with_one_embedding(kb):
    passages = search_knowledge('how many days to return')
    assert [c for c in kb.index.calls if c[0] == 'query'] == [('query', 'kb-v1', None)]
    assert len(kb.gemini.calls) == 1 and kb.gemini.calls[0]['task_type'] == 'RETRIEVAL_QUERY'
    assert kb.gemini.calls[0]['texts'] == ['how many days to return']
    assert passages[0]['title'] == 'BareONN Returns, Refunds & Hygiene Policy'
    assert passages[0]['section'] == '2. Standard Returns' and 'within 7 calendar days' in passages[0]['text']


def test_search_covers_every_topic(kb):
    passages = search_knowledge('shipping fee')
    assert len(passages) == 2 and passages[0]['title'].startswith('BareONN Shipping')


def test_a_price_question_finds_the_company_profile_table(kb):
    # A product question used to be filtered to topic 'product', so the price table never came back.
    add_kb_chunk(kb.index, 'product#0000', 'Refreshing Body Wash: massage onto wet skin, then rinse.', 'product',
                 title='BareONN Product Usage, Ingredients & Skin Sensitivity Policy', section='2. Product Reference Guide')
    add_kb_chunk(kb.index, 'company#0003', PRICE_TABLE, 'company', title='BareONN Company Profile',
                 section='4. Product Range')
    passages = search_knowledge('price of the BareONN Refreshing Body Wash')
    assert passages[0]['title'] == 'BareONN Company Profile' and '₹299' in passages[0]['text']


def test_the_trace_lists_every_passage_and_which_ones_the_reply_cites(kb, monkeypatch):
    add_kb_chunk(kb.index, 'returns#0001', 'Damaged items must be reported within 48 hours of delivery.', 'returns',
                 section='4. Damaged Items')
    add_kb_chunk(kb.index, 'company#0003', PRICE_TABLE, 'company', title='BareONN Company Profile',
                 section='4. Product Range')
    logged = []
    monkeypatch.setattr(knowledge, 'event', lambda tid, kind, detail: logged.append(detail))
    out = knowledge.knowledge_agent({'question': 'How many days after delivery can I return an item?', 'thread_id': 't',
                                     'intent': 'policy', 'topic': 'returns', 'history': [], 'profile': {}})
    [detail] = logged
    # Document, section and score of each passage, best first, without the passage text.
    assert detail['passages'] == [{'title': p['title'], 'section': p['section'], 'score': round(p['score'], 3)}
                                  for p in out['passages']]
    sources = out['answer'].split('\n\nSources:\n')[1]
    assert detail['cited'] == 3
    assert ['§' + p['section'] in sources for p in detail['passages']] == [True, True, True, False]


def test_keep_warm_pings_until_stopped_and_outlives_a_failed_ping(monkeypatch, caplog):
    pings = []

    class Index:
        def describe_index_stats(self):
            pings.append(time.monotonic())
            if len(pings) == 1:
                raise ConnectionError('Pinecone unreachable')

    monkeypatch.setattr(vectorstore, 'index', lambda: Index())
    stop = vectorstore.keep_warm(interval=0.01)
    deadline = time.monotonic() + 2
    while len(pings) < 3 and time.monotonic() < deadline:
        time.sleep(0.01)
    stop.set()
    assert len(pings) >= 3  # the first ping is immediate, and the failure did not end the loop
    assert 'Pinecone keep-warm request failed: ConnectionError: Pinecone unreachable' in caplog.text
    time.sleep(0.05)  # lets a ping already under way finish
    count = len(pings)
    time.sleep(0.05)
    assert len(pings) == count
