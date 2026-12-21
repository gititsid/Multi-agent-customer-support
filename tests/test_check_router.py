from typing import get_args

from app.agents.router import RouterDecision
from scripts import check_router


def test_check_router_reports_failures(fakes, capsys):
    fakes.llm.handle(RouterDecision, lambda call: RouterDecision(intent='general'))
    assert check_router.main() == 1
    out = capsys.readouterr().out
    assert 'PASS' in out and 'FAIL' in out and f'/{len(check_router.CASES)} passed' in out


def test_every_case_uses_a_valid_intent():
    valid = set(get_args(RouterDecision.model_fields['intent'].annotation))
    assert {intent for _, intent, _ in check_router.CASES} <= valid
