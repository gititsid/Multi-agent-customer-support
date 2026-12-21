from app.agents import prompts
from app.agents.nodes.out_of_scope import REPLY
from app.agents.router import RouterDecision, route


def test_out_of_scope_has_its_own_route():
    assert route({'intent': 'out_of_scope'}) == 'out_of_scope_agent'


def test_out_of_scope_gets_the_fixed_reply_without_an_answer_llm_call(ask, fakes):
    fakes.llm.structured(RouterDecision, RouterDecision(intent='out_of_scope'))
    state = ask('What is the capital of France?')
    assert state.values['answer'] == REPLY
    assert [c.schema for c in fakes.llm.calls] == [RouterDecision]
    assert not [c for c in fakes.index.calls if c[0] == 'query']


def test_router_prompt_no_longer_sends_everything_else_to_general():
    assert 'and anything else' not in prompts.ROUTER
    assert '- out_of_scope:' in prompts.ROUTER


def test_general_prompt_declines_unrelated_questions():
    assert 'decline' in prompts.GENERAL and 'no medical advice' in prompts.GENERAL.lower()
