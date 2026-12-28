"""End-to-end smoke tests for the graph, using the fakes and the test database."""
from app.agents.router import RouterDecision
from tests.fakes import add_kb_chunk


def test_status_question_reports_order_in_rupees(ask, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='order', order_id='BO-100004', order_action='status'))
    state = ask('Where is BO-100004?')
    assert state.values['intent'] == 'order'
    assert state.values['answer'] == 'Order BO-100004 status: In Transit. Amount: ₹299.00.'
    assert len(fakes.llm.calls) == 1  # the router only


def test_order_id_without_dash_is_normalised(ask, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='order', order_action='status'))
    assert ask('where is bo100004').values['order_id'] == 'BO-100004'


def test_policy_question_answers_from_the_knowledge_base_with_sources(ask, fakes):
    add_kb_chunk(fakes.index, 'returns#0000', 'Standard returns are accepted within 7 calendar days of delivery.', 'returns')
    fakes.llm.structured(RouterDecision, RouterDecision(intent='policy', topic='returns'))
    fakes.llm.reply('Unopened items can be returned within 7 days of delivery.')

    state = ask('What is the return window?')

    assert state.values['intent'] == 'policy'
    assert state.values['answer'] == ('Unopened items can be returned within 7 days of delivery.\n\n'
                                      'Sources:\nBareONN Returns, Refunds & Hygiene Policy\n  §2. Standard Returns')
    assert 'within 7 calendar days of delivery' in fakes.llm.calls[-1].user


def test_policy_question_without_matches_says_so(ask, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='policy', topic='returns'))
    state = ask('What is the return window?')
    assert state.values['answer'].startswith('I could not find a relevant BareONN policy')
    assert len(fakes.llm.calls) == 1
