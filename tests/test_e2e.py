"""One conversation through the HTTP API, covering every agent, with fake cloud services."""
from app.agents.router import RouterDecision
from app.db import get_order
from app.services.memory import MemoryOperation, MemoryOperations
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
    return RouterDecision(intent='general')


def remember_name(call):
    if 'customer: hi, i am sid' in call.user.lower() and "Customer's name is Sid." not in call.user:
        return MemoryOperations(operations=[MemoryOperation(op='add', content="Customer's name is Sid.")])
    return MemoryOperations()


def test_a_full_support_conversation(client, fakes):
    add_kb_chunk(fakes.index, 'returns#0000', 'Standard returns are accepted within 7 calendar days of delivery.', 'returns')
    fakes.llm.handle(RouterDecision, route_by_keywords).handle(MemoryOperations, remember_name)
    fakes.llm.reply('Hi Sid!', 'Sealed products can be returned within 7 days.', 'Your name is Sid.')

    def chat(question, thread=None):
        response = client.post('/api/chat', json={'question': question, 'thread_id': thread})
        assert response.status_code == 200, response.text
        return response.json()

    first = chat('Hi, I am Sid')
    thread = first['thread_id']
    assert first['answer'] == 'Hi Sid!'

    policy = chat('What is the return window?', thread)
    assert policy['answer'] == ('Sealed products can be returned within 7 days.\n\n'
                                'Sources: BareONN Returns, Refunds & Hygiene Policy (§2. Standard Returns)')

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
    assert "- Customer's name is Sid." in fakes.llm.calls_for(None)[-1].user
    assert [m['content'] for m in client.get(f'/api/memory/{thread}').json()['memories']] == ["Customer's name is Sid."]

    kinds = {e['kind'] for e in client.get(f'/api/events/{thread}').json()}
    assert {'memory_loaded', 'router', 'knowledge_agent', 'returns_agent', 'approval_decision',
            'order_agent', 'escalation_created', 'memory_updated'} <= kinds
