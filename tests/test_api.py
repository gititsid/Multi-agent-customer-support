"""HTTP-level tests. Startup runs for real against the test database, with fake cloud services."""


def test_console_page_renders(client):
    page = client.get('/')
    assert page.status_code == 200 and 'Escalation tickets' in page.text


def test_startup_does_not_embed_anything(client, fakes):
    assert client.get('/api/health').json()['ok'] is True
    assert fakes.gemini.calls == []


def test_knowledge_lists_ingested_documents(client):
    from app.db import upsert_document
    upsert_document({'slug': 'bareonn-returns-refunds-hygiene-policy', 'title': 'BareONN Returns, Refunds & Hygiene Policy',
                     'doc_code': 'POL-RET-02', 'doc_type': 'policies', 'topic': 'returns', 'version': '1.0',
                     'effective_date': 'November 1, 2026', 'file_hash': 'abc', 'chunk_count': 14})
    body = client.get('/api/knowledge').json()
    assert body['source'] == 'pinecone:kb-v1'
    assert body['documents'] == [{'slug': 'bareonn-returns-refunds-hygiene-policy',
                                  'title': 'BareONN Returns, Refunds & Hygiene Policy', 'doc_code': 'POL-RET-02',
                                  'topic': 'returns', 'chunks': 14}]


def test_orders_endpoint_shows_owners_and_tracking(client):
    orders = {o['id']: o for o in client.get('/api/orders').json()['orders']}
    assert len(orders) == 14
    assert (orders['BO-100004']['customer_id'], orders['BO-100004']['courier'],
            orders['BO-100004']['tracking_number']) == ('CUST-004', 'Blue Dart', 'BD7845120369')
    assert orders['BO-100004']['placed_at'] and orders['BO-100004']['expected_delivery_at']
    assert orders['BO-100001']['courier'] is None and orders['BO-100007']['expected_delivery_at'] is None