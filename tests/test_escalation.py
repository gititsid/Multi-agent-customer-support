from app.agents.router import RouterDecision
from app.db import create_escalation, escalations


def test_a_second_ticket_for_the_same_reason_reuses_the_open_one(db):
    first = create_escalation('t1', None, 'safety', 'P1', 'I got a rash')
    second = create_escalation('t1', 'BO-100006', 'safety', 'P1', 'Batch B2231, first used Monday')
    assert first['created'] is True and second['created'] is False
    assert second['ticket'] == first['ticket'] and first['ticket'].startswith('TKT-')
    [ticket] = escalations()
    assert ticket['summary'] == 'I got a rash\nBatch B2231, first used Monday'
    assert ticket['order_id'] == 'BO-100006'


def test_a_different_reason_or_thread_opens_a_new_ticket(db):
    a = create_escalation('t1', None, 'safety', 'P1', 'rash')
    b = create_escalation('t1', None, 'wants_human', 'P3', 'human please')
    c = create_escalation('t2', None, 'safety', 'P1', 'rash')
    assert len({a['ticket'], b['ticket'], c['ticket']}) == 3


def test_skin_reaction_opens_a_p1_safety_ticket_and_follows_the_protocol(ask, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='escalation', escalation_reason='safety', order_id='BO-100006'))
    state = ask('I got a rash after using the body lotion from BO-100006')

    [ticket] = escalations()
    assert (ticket['reason'], ticket['priority'], ticket['order_id']) == ('safety', 'P1', 'BO-100006')
    answer = state.values['answer']
    for step in ('stop using the product', 'plain cool water', 'doctor', 'batch number', ticket['ticket']):
        assert step in answer


def test_a_follow_up_message_is_added_to_the_same_ticket(ask, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='escalation', escalation_reason='safety'),
                         RouterDecision(intent='escalation', escalation_reason='safety'))
    ask('my face is burning after the face wash')
    state = ask('batch number is FW1123, I started using it yesterday')
    [ticket] = escalations()
    assert 'FW1123' in ticket['summary'] and 'added' in state.values['answer']


def test_asking_for_a_human_opens_a_p3_ticket(ask, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='escalation', escalation_reason='wants_human'))
    state = ask('I want to talk to a person')
    [ticket] = escalations()
    assert (ticket['reason'], ticket['priority']) == ('wants_human', 'P3')
    assert ticket['ticket'] in state.values['answer'] and '+91-99999-99999' in state.values['answer']


def test_escalations_endpoint_lists_tickets(client):
    create_escalation('t1', 'BO-100013', 'lost_parcel', 'P2', 'parcel never arrived')
    [ticket] = client.get('/api/escalations').json()
    assert ticket['ticket'].startswith('TKT-') and ticket['order_id'] == 'BO-100013'
    assert (ticket['reason'], ticket['priority'], ticket['status']) == ('lost_parcel', 'P2', 'open')
