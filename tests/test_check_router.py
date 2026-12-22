from typing import get_args

from app.agents.router import RouterDecision
from scripts import check_router


def test_check_router_reports_failures(fakes, capsys):
    fakes.llm.handle(RouterDecision, lambda call: RouterDecision(intent='general'))
    assert check_router.main([]) == 1
    out = capsys.readouterr().out
    total = len(check_router.CASES) + len(check_router.FOLLOW_UPS)
    assert 'PASS' in out and 'FAIL' in out and f'/{total} passed' in out


def test_follow_up_cases_send_the_awaited_detail_to_the_llm(fakes, capsys):
    fakes.llm.handle(RouterDecision, lambda call: RouterDecision(intent='general'))
    check_router.main(['llm'])
    inputs = [c.user for c in fakes.llm.calls_for(RouterDecision)]
    assert sum('The assistant is waiting for:' in text for text in inputs) == len(check_router.FOLLOW_UPS)


def test_every_case_uses_a_valid_intent():
    valid = set(get_args(RouterDecision.model_fields['intent'].annotation))
    intents = {intent for _, intent, _ in check_router.CASES}
    intents |= {case[4] for case in check_router.FOLLOW_UPS}
    assert intents <= valid
