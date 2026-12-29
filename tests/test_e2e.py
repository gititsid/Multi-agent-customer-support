"""One conversation through the HTTP API, covering every agent, with fake cloud services."""
from app.agents.nodes import orders
from app.agents.router import RouterDecision
from app.db import get_order
from app.services.memory import MemoryUpdate
from tests.demo_data import AARAV, MEERA, sign_in
from tests.fakes import add_kb_chunk


def route_by_keywords(call):
    """Stands in for the LLM router, looking only at the latest message."""
    q = call.user.rsplit('Latest customer message:\n', 1)[-1].lower()
    if 'return window' in q:
        return RouterDecision(intent='policy', topic='returns')
    if 'return' in q:
        return RouterDecision(intent='returns', return_reason='change_of_mind', opened=False)
    if 'cancel' in q:
        return RouterDecision(intent='order', order_action='cancel')
    if 'rash' in q:
        return RouterDecision(intent='escalation', escalation_reason='safety')
    return RouterDecision(intent='general', personal_fact='i am sid' in q)


def remember_name(call):
    if 'customer: hi, i am sid' in call.user.lower() and 'Name: Sid' not in call.user:
        return MemoryUpdate(name='Sid')
    return MemoryUpdate()


def test_a_full_support_conversation(client, fakes):
    add_kb_chunk(fakes.index, 'returns#0000', 'Standard returns are accepted within 7 calendar days of delivery.', 'returns')
    fakes.llm.handle(RouterDecision, route_by_keywords)
    fakes.memory_llm.handle(MemoryUpdate, remember_name)
    fakes.llm.reply('Hi Sid!', 'Sealed products can be returned within 7 days.', 'Your name is Sid.')

    def chat(question, thread=None):
        response = client.post('/api/chat', json={'question': question, 'thread_id': thread})
        assert response.status_code == 200, response.text
        return response.json()

    sign_in(client, AARAV)  # the return and the cancellation below are for Aarav's orders
    first = chat('Hi, I am Sid')
    thread = first['thread_id']
    assert first['answer'] == 'Hi Sid!'

    policy = chat('What is the return window?', thread)
    assert policy['answer'] == ('Sealed products can be returned within 7 days.\n\n'
                                'Sources:\nBareONN Returns, Refunds & Hygiene Policy\n  §2. Standard Returns')

    refund = chat('I want to return BO-100007, it is sealed', thread)
    assert refund['status'] == 'approval_required' and refund['approval']['type'] == 'refund'
    blocked = client.post('/api/chat', json={'question': 'hello?', 'thread_id': thread})
    assert blocked.status_code == 409
    approved = client.post('/api/approve', json={'thread_id': thread, 'approved': True}).json()
    assert approved['status'] == 'completed' and get_order('BO-100007')['refunded'] is True

    cancel = chat('Please cancel BO-100001', thread)
    assert cancel['approval']['type'] == 'cancel' and cancel['approval']['order_id'] == 'BO-100001'
    client.post('/api/approve', json={'thread_id': thread, 'approved': True})
    assert get_order('BO-100001')['status'] == 'Cancelled'

    safety = chat('I got a rash from the face wash', thread)
    [ticket] = client.get('/api/escalations').json()
    assert ticket['priority'] == 'P1' and ticket['ticket'] in safety['answer']

    recall = chat('What is my name?', thread)
    assert recall['answer'] == 'Your name is Sid.'
    assert 'Name: Sid' in fakes.llm.calls_for(None)[-1].user
    assert client.get(f'/api/memory/{thread}').json()['profile']['name'] == 'Sid'
    assert not [c for c in fakes.index.calls if c[1] == 'thread-memory']  # memory never goes to Pinecone

    kinds = {e['kind'] for e in client.get(f'/api/events/{thread}').json()}
    assert {'memory_loaded', 'router', 'knowledge_agent', 'returns_agent', 'approval_decision',
            'order_agent', 'escalation_created', 'memory_updated'} <= kinds


def route_order_requests(call):
    """Stands in for the LLM router for order messages, looking only at the latest message. "cancel it" is about the
    order discussed earlier; "cancel my order" is not."""
    q = call.user.rsplit('Latest customer message:\n', 1)[-1].split('\n\n')[0].strip().lower()
    return RouterDecision(intent='order', order_action='cancel' if 'cancel' in q else 'status',
                          same_order=q == 'cancel it')


def test_a_signed_in_customer_tracks_and_cancels_without_an_order_id(client, fakes):
    fakes.llm.handle(RouterDecision, route_order_requests)

    def chat(question, thread=None):
        response = client.post('/api/chat', json={'question': question, 'thread_id': thread})
        assert response.status_code == 200, response.text
        return response.json()

    sign_in(client, AARAV)
    listed = chat('Where is my order?')
    thread = listed['thread_id']
    assert listed['answer'].startswith('Your orders in progress:\n1. BO-100001 · ')
    assert '\n2. BO-100014 · ' in listed['answer']
    tracked = chat('2', thread)
    assert tracked['answer'].startswith('Order BO-100014 · Daily Hydration Moisturizer (100 ml)\nStatus: In Transit')
    assert 'Tracking number: BD7845133590' in tracked['answer']
    # "cancel it" is about BO-100014, which is in transit, so it can only be refused at the doorstep.
    assert 'refuse the parcel at the doorstep' in chat('cancel it', thread)['answer']

    # "Cancel my order" isn't about BO-100014, so the account decides: BO-100001 is the only order that can still be
    # cancelled, and it goes straight to approval.
    cancel = chat('Cancel my order', thread)
    assert cancel['status'] == 'approval_required' and cancel['approval']['order_id'] == 'BO-100001'
    assert 'Order discussed earlier: BO-100014.' in fakes.llm.calls_for(RouterDecision)[-1].user
    done = client.post('/api/approve', json={'thread_id': thread, 'approved': True}).json()
    assert done['status'] == 'completed' and get_order('BO-100001')['status'] == 'Cancelled'

    router = [e['detail'] for e in client.get(f'/api/events/{thread}').json() if e['kind'] == 'router']
    assert [r['classifier'] for r in router] == ['llm', 'list_choice', 'llm', 'llm'] and all(r['signed_in'] for r in router)
    assert [(r['earlier_order'], r['same_order']) for r in router[2:]] == [('BO-100014', True), ('BO-100014', False)]
    assert len(fakes.llm.calls_for(RouterDecision)) == 3  # four messages: "2" needed no router call

    sign_in(client, MEERA)
    refused = client.post('/api/chat', json={'question': 'what did Aarav order?', 'thread_id': thread})
    assert refused.status_code == 403

    sign_in(client, None)
    guest = chat('Cancel BO-100004')
    assert guest['answer'] == orders.SIGN_IN and get_order('BO-100004')['status'] == 'In Transit'