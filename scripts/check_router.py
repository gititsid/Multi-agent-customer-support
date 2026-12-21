"""Check the real LLM router against labelled messages. Makes one LLM call per message (about 17).

    uv run python scripts/check_router.py

Exits with status 1 if any message gets the wrong intent (or wrong order action / return reason).
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agents import prompts  # noqa: E402
from app.agents.router import RouterDecision, _router_input  # noqa: E402
from app.services.llm import structured  # noqa: E402

# (message, expected intent, other expected fields)
CASES = [
    ('What is an LLM?', 'out_of_scope', {}),
    ('What is the capital of France?', 'out_of_scope', {}),
    ('Write a Python function to reverse a string', 'out_of_scope', {}),
    ('Who won the cricket match yesterday?', 'out_of_scope', {}),
    ('How often should I wash my hair?', 'general', {}),
    ('Any tips for dry skin in winter?', 'general', {}),
    ('Hi there!', 'general', {}),
    ('Who is BareONN?', 'general', {}),
    ("What's my name?", 'general', {}),
    ('What is the return window?', 'policy', {}),
    ('Do you offer cash on delivery?', 'policy', {}),
    ('Is the face wash okay for oily skin?', 'product', {}),
    ('Where is BO-100004?', 'order', {'order_action': 'status'}),
    ('Please cancel BO-100001', 'order', {'order_action': 'cancel'}),
    ('I want to return BO-100007, it is still sealed, I changed my mind', 'returns',
     {'return_reason': 'change_of_mind', 'opened': False}),
    ('I got a rash after using the body lotion', 'escalation', {'escalation_reason': 'safety'}),
    ('Let me talk to a real person', 'escalation', {'escalation_reason': 'wants_human'}),
]


def main():
    failures = 0
    for message, intent, fields in CASES:
        started = time.time()
        try:
            got = structured(RouterDecision, prompts.ROUTER, _router_input([], message))
            actual = {'intent': got.intent, **{k: getattr(got, k) for k in fields}}
        except Exception as e:
            actual = {'error': f'{type(e).__name__}: {str(e)[:120]}'}
        expected = {'intent': intent, **fields}
        ok = actual == expected
        failures += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {time.time() - started:4.1f}s  {message!r}")
        if not ok:
            print(f'      expected {expected}\n      got      {actual}')
    print(f'\n{len(CASES) - failures}/{len(CASES)} passed')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
