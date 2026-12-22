"""Router with the Decisions API: classification without an LLM call, fallbacks to the LLM router,
and the decision_only mode that never calls the LLM."""
from types import SimpleNamespace
import pytest
from app.agents import router as r
from app.agents.router import RouterDecision
from app.config import settings
from app.domain.rules import normalise_new_value


def _ans(reply=None, **choices):
    """Fake Decisions answers. reply is P(true) for the yes/no reply_to_prompt question, when it was asked."""
    base = {'intent': 'general', 'topic': 'none', 'order_action': 'status', 'return_reason': 'unknown',
            'opened': 'not_stated', 'escalation_reason': 'other'}
    base.update(choices)
    conf = base.pop('confidence', 0.95) if 'confidence' in base else 0.95
    answers = {k: SimpleNamespace(choice=v, confidence=conf) for k, v in base.items()}
    if reply is not None:
        answers['reply_to_prompt'] = SimpleNamespace(noul=reply, confidence=max(reply, 1 - reply))
    return answers


@pytest.fixture(autouse=True)
def decision_mode(monkeypatch):
    monkeypatch.setattr(settings, 'router_provider', 'decision')
    monkeypatch.setattr(r, 'event', lambda *a, **k: None)


def test_order_status_uses_no_llm(fakes, monkeypatch):
    monkeypatch.setattr(r, 'decide', lambda text, q: _ans(intent='order', order_action='status'))
    out = r.router({'question': 'Where is BO-100004?', 'thread_id': 't', 'history': []})
    assert (out['intent'], out['order_action'], out['order_id']) == ('order', 'status', 'BO-100004')
    assert not fakes.llm.calls


def test_returns_fields_and_opened(fakes, monkeypatch):
    monkeypatch.setattr(r, 'decide', lambda text, q: _ans(intent='returns', return_reason='change_of_mind', opened='sealed'))
    out = r.router({'question': 'return BO-100007', 'thread_id': 't', 'history': []})
    assert (out['return_reason'], out['opened'], out['order_action']) == ('change_of_mind', False, None)


def test_low_confidence_falls_back_to_llm(fakes, monkeypatch):
    monkeypatch.setattr(r, 'decide', lambda text, q: _ans(intent='order', confidence=0.3))
    fakes.llm.structured(RouterDecision, RouterDecision(intent='policy'))
    assert r.router({'question': 'hmm', 'thread_id': 't', 'history': []})['intent'] == 'policy'


def test_order_change_goes_to_llm_for_new_value(fakes, monkeypatch):
    monkeypatch.setattr(r, 'decide', lambda text, q: _ans(intent='order', order_action='modify_phone'))
    fakes.llm.structured(RouterDecision, RouterDecision(intent='order', order_action='modify_phone', new_value='9876543210'))
    assert r.router({'question': 'change phone to 9876543210', 'thread_id': 't', 'history': []})['new_value'] == '9876543210'


def _boom(text, q):
    raise RuntimeError('503')


def test_api_error_falls_back_to_llm(fakes, monkeypatch):
    monkeypatch.setattr(r, 'decide', _boom)
    fakes.llm.structured(RouterDecision, RouterDecision(intent='product'))
    assert r.router({'question': 'is it ok for oily skin', 'thread_id': 't', 'history': []})['intent'] == 'product'


# decision_only: the Decisions API alone, never the LLM

@pytest.fixture
def strict(monkeypatch):
    monkeypatch.setattr(settings, 'router_provider', 'decision_only')


def test_decision_only_accepts_a_low_confidence_intent(strict, fakes, monkeypatch):
    monkeypatch.setattr(r, 'decide', lambda text, q: _ans(intent='policy', confidence=0.3))
    assert r.router({'question': 'hmm', 'thread_id': 't', 'history': []})['intent'] == 'policy'
    assert not fakes.llm.calls


def test_decision_only_order_change_without_a_value_makes_no_llm_call(strict, fakes, monkeypatch):
    monkeypatch.setattr(r, 'decide', lambda text, q: _ans(intent='order', order_action='modify_phone'))
    out = r.router({'question': 'I want to change my phone number', 'thread_id': 't', 'history': []})
    assert (out['intent'], out['order_action'], out['new_value']) == ('order', 'modify_phone', None)
    assert not fakes.llm.calls


def test_decision_only_finds_a_phone_number_in_the_message(strict, fakes, monkeypatch):
    monkeypatch.setattr(r, 'decide', lambda text, q: _ans(intent='order', order_action='modify_phone'))
    out = r.router({'question': 'change phone on BO-100001 to 98200 11223', 'thread_id': 't', 'history': []})
    assert out['order_id'] == 'BO-100001'
    assert normalise_new_value('phone', out['new_value']) == '9820011223'
    assert not fakes.llm.calls


def test_decision_only_never_reads_an_address_from_a_one_message_request(strict, fakes, monkeypatch):
    monkeypatch.setattr(r, 'decide', lambda text, q: _ans(intent='order', order_action='modify_address'))
    out = r.router({'question': 'change address on BO-100001 to Flat 14, Sea View', 'thread_id': 't', 'history': []})
    assert out['new_value'] is None


def test_decision_only_api_error_routes_to_general_without_the_llm(strict, fakes, monkeypatch):
    monkeypatch.setattr(r, 'decide', _boom)
    assert r.router({'question': 'is it ok for oily skin', 'thread_id': 't', 'history': []})['intent'] == 'general'
    assert not fakes.llm.calls


# Follow-up replies to what order_agent asked for (state['awaiting'])

PHONE_VALUE = {'action': 'modify_phone', 'need': 'value', 'order_id': 'BO-100001'}
ADDRESS_VALUE = {'action': 'modify_address', 'need': 'value', 'order_id': 'BO-100001'}
PHONE_ORDER_ID = {'action': 'modify_phone', 'need': 'order_id', 'order_id': None}


def _turn(question, awaiting=None, order_id=''):
    return {'question': question, 'thread_id': 't', 'history': [], 'awaiting': awaiting, 'order_id': order_id}


def _scripted(monkeypatch, answers):
    """Make decide() return answers and record the questions it was sent."""
    sent = []

    def fake(text, questions):
        sent.append(questions)
        return answers
    monkeypatch.setattr(r, 'decide', fake)
    return sent


def test_reply_question_is_sent_only_while_something_is_awaited(strict, fakes, monkeypatch):
    sent = _scripted(monkeypatch, _ans(intent='policy', reply=0.1))
    r.router(_turn('what is the return window?'))
    r.router(_turn('what is the return window?', PHONE_VALUE, 'BO-100001'))
    assert 'reply_to_prompt' not in sent[0]
    question = sent[1]['reply_to_prompt']
    assert question['type'] == 'noul' and 'the new phone number for order BO-100001' in question['instructions']


def test_an_awaited_phone_number_continues_the_change(strict, fakes, monkeypatch):
    _scripted(monkeypatch, _ans(intent='general', confidence=0.3, reply=0.9))
    out = r.router(_turn('98200 11223', PHONE_VALUE, 'BO-100001'))
    assert (out['intent'], out['order_action'], out['order_id']) == ('order', 'modify_phone', 'BO-100001')
    assert normalise_new_value('phone', out['new_value']) == '9820011223'
    assert out['awaiting'] is None and not fakes.llm.calls


def test_an_awaited_address_is_the_whole_message(strict, fakes, monkeypatch):
    _scripted(monkeypatch, _ans(reply=0.8))
    out = r.router(_turn('  Flat 14, Sea View Apartments, Bandra West ', ADDRESS_VALUE, 'BO-100001'))
    assert (out['order_action'], out['new_value']) == ('modify_address', 'Flat 14, Sea View Apartments, Bandra West')


def test_an_invalid_awaited_value_is_passed_on_for_order_agent_to_reject(strict, fakes, monkeypatch):
    _scripted(monkeypatch, _ans(reply=0.7))
    assert r.router(_turn('12345', PHONE_VALUE, 'BO-100001'))['new_value'] == '12345'


def test_an_awaited_order_id_continues_the_request(strict, fakes, monkeypatch):
    _scripted(monkeypatch, _ans(reply=0.95))
    out = r.router(_turn('it is BO-100001', PHONE_ORDER_ID))
    assert (out['intent'], out['order_action'], out['order_id'], out['new_value']) == \
        ('order', 'modify_phone', 'BO-100001', None)


def test_an_order_id_reply_can_also_carry_the_new_phone_number(strict, fakes, monkeypatch):
    _scripted(monkeypatch, _ans(reply=0.95))
    out = r.router(_turn('BO-100001, new number 9820011223', PHONE_ORDER_ID))
    assert (out['order_id'], normalise_new_value('phone', out['new_value'])) == ('BO-100001', '9820011223')


def test_a_new_request_while_awaiting_is_routed_normally(strict, fakes, monkeypatch):
    _scripted(monkeypatch, _ans(intent='order', order_action='status', reply=0.1))
    out = r.router(_turn('where is my order?', ADDRESS_VALUE, 'BO-100001'))
    assert (out['intent'], out['order_action'], out['new_value'], out['awaiting']) == ('order', 'status', None, None)


def test_hybrid_mode_answers_an_awaited_reply_without_the_llm(fakes, monkeypatch):
    _scripted(monkeypatch, _ans(intent='order', order_action='modify_phone', confidence=0.2, reply=0.9))
    out = r.router(_turn('9820011223', PHONE_VALUE, 'BO-100001'))
    assert (out['order_action'], out['new_value']) == ('modify_phone', '9820011223')
    assert not fakes.llm.calls