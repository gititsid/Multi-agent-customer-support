"""Check the real router against labelled messages. Makes one router call per message (about 40).

    uv run python scripts/check_router.py [llm|decision|decision_only]
The optional argument picks the router provider (default: ROUTER_PROVIDER). Nothing is written to the database.

Exits with status 1 if any message gets the wrong intent (or wrong order action / return reason / follow-up
handling / profile field / personal-fact gate).
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agents import router as router_module  # noqa: E402
from app.agents.nodes.orders import ASK_FOR  # noqa: E402
from app.config import settings  # noqa: E402
from app.domain.rules import normalise_new_value  # noqa: E402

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
    ('Is the face wash okay for oily skin?', 'product', {'skin_type': None, 'personal_fact': False}),
    ('How much does the Refreshing Body Wash cost?', 'product', {}),
    ('Where is BO-100004?', 'order', {'order_action': 'status', 'personal_fact': False}),
    ('Please cancel BO-100001', 'order', {'order_action': 'cancel'}),
    # Signed-in customers rarely know the order ID: order_agent then looks at their recent orders.
    ('Where is my order?', 'order', {'order_action': 'status'}),
    ('Has my parcel shipped yet?', 'order', {'order_action': 'status'}),
    ('I want to cancel my order', 'order', {'order_action': 'cancel'}),
    ('Change the phone number on my order to 9820011223', 'order', {'order_action': 'modify_phone'}),
    ('Do I have any delivered orders?', 'order', {'order_action': 'list'}),
    ('Show me all my orders', 'order', {'order_action': 'list'}),
    ('I want to return BO-100007, it is still sealed, I changed my mind', 'returns',
     {'return_reason': 'change_of_mind', 'opened': False}),
    ('I got a rash after using the body lotion', 'escalation', {'escalation_reason': 'safety'}),
    ('Let me talk to a real person', 'escalation', {'escalation_reason': 'wants_human'}),
    # Profile choices and the personal-fact gate for memory (asking about a skin type is not stating it).
    ('I have oily skin, which face wash should I use?', 'product', {'skin_type': 'oily'}),
    ("Hi, I'm Sid", 'general', {'personal_fact': True}),
    ("What's my name?", 'general', {'personal_fact': False}),
    ("I'm allergic to menthol, does the beard oil contain it?", 'product', {'personal_fact': True}),
    ('Just so you know, I prefer WhatsApp over phone calls', 'general', {'contact_preference': 'whatsapp'}),
]


def _waiting(action, need='value'):
    return {'action': action, 'need': need, 'order_id': None if need == 'order_id' else 'BO-100001'}


# Replies to a question order_agent asked: (customer's first message, assistant's question, state['awaiting'],
# latest message, expected intent, other expected fields). new_value is compared after normalise_new_value.
FOLLOW_UPS = [
    ('I want to change my phone number', 'Please share your order ID. It looks like BO-100004.',
     _waiting('modify_phone', 'order_id'), 'BO-100001', 'order',
     {'answers_last_question': True, 'order_action': 'modify_phone'}),
    ('I need to change the phone number on BO-100001', ASK_FOR['phone'], _waiting('modify_phone'),
     '98200 11223', 'order', {'answers_last_question': True, 'new_value': '9820011223'}),
    ('I want to change my address on BO-100001', ASK_FOR['address'], _waiting('modify_address'),
     'Flat 14, Sea View Apartments, Bandra West, Mumbai', 'order',
     {'answers_last_question': True, 'new_value': 'Flat 14, Sea View Apartments, Bandra West, Mumbai'}),
    ('I want to change the pin code on BO-100001', ASK_FOR['pincode'], _waiting('modify_pincode'),
     'new pin is 400069', 'order', {'answers_last_question': True, 'new_value': '400069'}),
    ('I want to change my address on BO-100001', ASK_FOR['address'], _waiting('modify_address'),
     'actually, what is the return window?', 'policy', {'answers_last_question': False}),
]


TRACKING_REPLY = ('Order BO-100014 · Daily Hydration Moisturizer (100 ml)\nStatus: In Transit\n'
                  '✓ Placed → ✓ Packed → ● In Transit → ○ Out for Delivery → ○ Delivered\n'
                  'Expected delivery: Thu, 31 Dec\nCourier: Blue Dart · Tracking number: BD7845133590')
RETURN_QUESTION = ('I can help with that. Why would you like to return order BO-100007: you changed your mind, it '
                   'arrived damaged or leaking, it is the wrong item, it is expired, or the product seems defective? '
                   'And is the bottle still factory-sealed?')
CANCELLED_REPLY = ('Order BO-100001 is now cancelled. ₹299.00 will be refunded to your original payment method. Refunds '
                   'start within 24 business hours of cancellation and then take 2–4 business days.')

# Messages after an order was discussed: (customer's first message, assistant's reply, the order discussed, latest
# message, expected intent, other expected fields). same_order says whether the latest message is about that order.
SAME_ORDER = [
    ('Where is BO-100014?', TRACKING_REPLY, 'BO-100014', 'has it shipped?', 'order',
     {'order_action': 'status', 'same_order': True}),
    ('Where is BO-100014?', TRACKING_REPLY, 'BO-100014', 'cancel it', 'order',
     {'order_action': 'cancel', 'same_order': True}),
    ('Where is BO-100014?', TRACKING_REPLY, 'BO-100014', 'Do I have any delivered orders?', 'order',
     {'order_action': 'list', 'same_order': False}),
    ('Where is BO-100014?', TRACKING_REPLY, 'BO-100014', 'I want to return my other order', 'returns',
     {'same_order': False}),
    ('I want to return BO-100007', RETURN_QUESTION, 'BO-100007', 'changed my mind, it is still sealed', 'returns',
     {'return_reason': 'change_of_mind', 'opened': False, 'same_order': True}),
    ('Cancel BO-100001', CANCELLED_REPLY, 'BO-100001', 'return my order', 'returns', {'same_order': False}),
]


def _run(message, prior=(), awaiting=None, fields=(), earlier=None):
    """Classify the way router() does and return the fields being checked."""
    got, _ = router_module._classify('check', list(prior), message, awaiting, earlier)
    got = router_module._apply_awaiting(got, awaiting, message)
    actual = {'intent': got.intent, **{k: getattr(got, k) for k in fields}}
    if 'new_value' in fields:
        actual['new_value'] = normalise_new_value(awaiting['action'].removeprefix('modify_'), got.new_value)
    return actual


def _prior(first, reply):
    return [{'role': 'user', 'content': first}, {'role': 'assistant', 'content': reply}]


def _cases():
    """(message, earlier messages, what the assistant is waiting for, the order discussed earlier, expected)."""
    for message, intent, fields in CASES:
        yield message, (), None, None, {'intent': intent, **fields}
    for first, asked, awaiting, message, intent, fields in FOLLOW_UPS:
        yield message, _prior(first, asked), awaiting, None, {'intent': intent, **fields}
    for first, reply, earlier, message, intent, fields in SAME_ORDER:
        yield message, _prior(first, reply), None, earlier, {'intent': intent, **fields}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    saved = settings.router_provider, router_module.event
    fallbacks = []
    router_module.event = lambda tid, kind, detail: fallbacks.append(detail)  # no database writes
    try:
        if argv:
            settings.router_provider = argv[0]
        print(f'router provider: {settings.router_provider}')
        failures = total = 0
        for message, prior, awaiting, earlier, expected in _cases():
            started = time.time()
            try:
                actual = _run(message, prior, awaiting, [k for k in expected if k != 'intent'], earlier)
            except Exception as e:
                actual = {'error': f'{type(e).__name__}: {str(e)[:120]}'}
            ok = actual == expected
            failures += not ok
            total += 1
            if awaiting:
                label = f"{message!r} (awaiting {awaiting['need']})"
            else:
                label = f'{message!r} (after {earlier})' if earlier else repr(message)
            print(f"{'PASS' if ok else 'FAIL'}  {time.time() - started:4.1f}s  {label}")
            if not ok:
                print(f'      expected {expected}\n      got      {actual}')
        print(f'\nfallbacks to the LLM or general: {len(fallbacks)}')
        print(f'{total - failures}/{total} passed')
        return 1 if failures else 0
    finally:
        settings.router_provider, router_module.event = saved


if __name__ == '__main__':
    sys.exit(main())
