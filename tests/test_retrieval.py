import pytest

from app.services.vectorstore import search_knowledge
from tests.fakes import add_kb_chunk


@pytest.fixture
def kb(fakes):
    add_kb_chunk(fakes.index, 'returns#0000', 'Standard returns are accepted within 7 calendar days of delivery.', 'returns')
    add_kb_chunk(fakes.index, 'shipping#0000', 'Free prepaid shipping on orders of 499 and above.', 'shipping',
                 title='BareONN Shipping, Delivery & Transit Damage Policy', section='3. Shipping Fees')
    return fakes


def test_topic_becomes_a_metadata_filter(kb):
    passages = search_knowledge('how many days to return', topic='returns')
    assert [p['title'] for p in passages] == ['BareONN Returns, Refunds & Hygiene Policy']
    assert kb.index.calls[-1] == ('query', 'kb-v1', {'topic': {'$eq': 'returns'}})
    assert passages[0]['section'] == '2. Standard Returns' and 'within 7 calendar days' in passages[0]['text']


def test_no_topic_searches_everything(kb):
    passages = search_knowledge('shipping fee', topic='none')
    assert kb.index.calls[-1] == ('query', 'kb-v1', None)
    assert len(passages) == 2 and passages[0]['title'].startswith('BareONN Shipping')


def test_empty_filtered_search_retries_without_filter_and_one_embedding(kb):
    passages = search_knowledge('shipping fee', topic='payment')
    assert [c[2] for c in kb.index.calls if c[0] == 'query'] == [{'topic': {'$eq': 'payment'}}, None]
    assert len(passages) == 2
    assert len(kb.gemini.calls) == 1 and kb.gemini.calls[0]['task_type'] == 'RETRIEVAL_QUERY'
