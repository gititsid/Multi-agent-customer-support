from app.agents.router import RouterDecision
from app.db import connect, escalations, get_order
from tests.demo_data import owner_of, sign_in


def returns(order_id, reason, opened=None, same_order=False):
    return RouterDecision(intent='returns', order_id=order_id, return_reason=reason, opened=opened,
                          same_order=same_order)


def action_requests():
    with connect() as c:
        return c.execute('SELECT * FROM action_requests ORDER BY created_at').fetchall()


def test_sealed_return_waits_for_approval_then_refunds(ask, decide, fakes):
    fakes.llm.structured(RouterDecision, returns('BO-100007', 'change_of_mind', False))
    state = ask('I want to return BO-100007, it is unopened, I changed my mind', customer=owner_of('BO-100007'))

    [pending] = state.interrupts
    assert (pending.value['type'], pending.value['order_id'], pending.value['amount']) == ('refund', 'BO-100007', 279.0)
    assert pending.value['summary'].startswith('Standard return (sealed, within 7 days)')
    assert get_order('BO-100007')['refunded'] is False

    state = decide(True)
    order = get_order('BO-100007')
    assert order['refunded'] is True and order['status'] == 'Refund approved'
    assert 'approved' in state.values['answer'] and '₹279.00' in state.values['answer']
    [request] = action_requests()
    assert (request['action_type'], request['decision']) == ('refund', 'approved')


def test_rejected_return_leaves_the_order_unchanged(ask, decide, fakes):
    fakes.llm.structured(RouterDecision, returns('BO-100007', 'change_of_mind', False))
    ask('Return BO-100007 please, still sealed', customer=owner_of('BO-100007'))
    state = decide(False)
    assert get_order('BO-100007')['refunded'] is False
    assert 'not approved' in state.values['answer']
    assert action_requests()[0]['decision'] == 'rejected'


def test_resuming_reruns_the_node_without_a_second_request(ask, decide, fakes):
    fakes.llm.structured(RouterDecision, returns('BO-100007', 'change_of_mind', False))
    ask('Return BO-100007, sealed', customer=owner_of('BO-100007'))
    decide(True)
    assert len(action_requests()) == 1


def test_approval_rechecks_the_order_at_decision_time(ask, decide, fakes):
    fakes.llm.structured(RouterDecision, returns('BO-100007', 'change_of_mind', False))
    ask('Return BO-100007, sealed', customer=owner_of('BO-100007'))
    with connect() as c:
        c.execute("UPDATE orders SET refunded=TRUE, status='Refund approved' WHERE id='BO-100007'")
    state = decide(True)
    assert action_requests()[0]['decision'] == 'already_refunded'
    assert 'already been refunded' in state.values['answer']


def test_return_outside_the_window_is_explained_without_approval(ask, fakes):
    fakes.llm.structured(RouterDecision, returns('BO-100009', 'change_of_mind', False))
    state = ask('I want to return BO-100009, never opened', customer=owner_of('BO-100009'))
    assert not state.interrupts
    assert 'return window has closed' in state.values['answer']
    assert action_requests() == []


def test_missing_details_get_a_follow_up_question(ask, fakes):
    fakes.llm.structured(RouterDecision, returns('BO-100007', 'unknown'))
    state = ask('I want to return BO-100007', customer=owner_of('BO-100007'))
    assert not state.interrupts and 'Why would you like to return' in state.values['answer']


def test_follow_up_answer_completes_the_return(ask, fakes):
    fakes.llm.structured(RouterDecision, returns('BO-100007', 'unknown'),
                         returns(None, 'change_of_mind', False, same_order=True))
    ask('I want to return BO-100007', customer=owner_of('BO-100007'))
    state = ask('changed my mind, it is still sealed', customer=owner_of('BO-100007'))
    assert state.interrupts and state.interrupts[0].value['order_id'] == 'BO-100007'


def test_first_order_guarantee_is_capped_store_credit(ask, decide, fakes):
    fakes.llm.structured(RouterDecision, returns('BO-100008', 'first_order_dislike', True))
    state = ask('I opened the hair duo from BO-100008 and did not like the smell', customer=owner_of('BO-100008'))
    assert state.interrupts[0].value['amount'] == 349.0
    state = decide(True)
    assert '₹349.00 as BareONN Store Credit' in state.values['answer']


def test_repeat_customer_cannot_return_an_opened_product(ask, fakes):
    fakes.llm.structured(RouterDecision, returns('BO-100007', 'change_of_mind', True))
    state = ask('I opened BO-100007 and want to return it', customer=owner_of('BO-100007'))
    assert not state.interrupts and "can't be returned for hygiene reasons" in state.values['answer']


def test_skin_reaction_during_a_return_opens_a_safety_ticket(ask, fakes):
    fakes.llm.structured(RouterDecision, returns('BO-100006', 'skin_reaction', True))
    state = ask('return BO-100006, the lotion gave me a rash', customer=owner_of('BO-100006'))
    [ticket] = escalations()
    assert (ticket['reason'], ticket['priority'], ticket['order_id']) == ('safety', 'P1', 'BO-100006')
    assert not state.interrupts and 'stop using the product' in state.values['answer']


def test_lost_parcel_is_escalated_to_logistics(ask, fakes):
    fakes.llm.structured(RouterDecision, returns('BO-100013', 'unknown'))
    state = ask('I want a refund for BO-100013, it never arrived', customer=owner_of('BO-100013'))
    [ticket] = escalations()
    assert (ticket['reason'], ticket['priority']) == ('lost_parcel', 'P2')
    assert ticket['ticket'] in state.values['answer']


def test_refund_requests_endpoint_reads_action_requests(client, fakes):
    fakes.llm.structured(RouterDecision, returns('BO-100007', 'change_of_mind', False))
    sign_in(client, owner_of('BO-100007'))
    body = client.post('/api/chat', json={'question': 'Return BO-100007, sealed'}).json()
    assert body['status'] == 'approval_required' and body['approval']['type'] == 'refund'
    [request] = client.get(f"/api/refund-requests/{body['thread_id']}").json()
    assert (request['order_id'], request['decision'], request['amount']) == ('BO-100007', 'pending', 279.0)

    done = client.post('/api/approve', json={'thread_id': body['thread_id'], 'approved': True}).json()
    assert done['status'] == 'completed' and 'approved' in done['answer']
    assert client.get(f"/api/refund-requests/{body['thread_id']}").json()[0]['decision'] == 'approved'
