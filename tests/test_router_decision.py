"""Router with the Decisions API: classification without an LLM call, fallbacks to the LLM router,
and the decision_only mode that never calls the LLM."""
from types import SimpleNamespace
import pytest
from app.agents import router as r
from app.agents.router import RouterDecision
from app.config import settings
from app.domain.rules import normalise_new_value


def _noul(p):
    return SimpleNamespace(noul=p, confidence=max(p, 1 - p))


def _ans(reply=None, personal_fact=0.0, dispute=None, rewrite=None, same_order=None, **choices):
    """Fake Decisions answers. reply is P(true) for the yes/no reply_to_prompt question, when it was asked;
    personal_fact is P(true) for the personal-fact gate; dispute is P(true) for disputes_answer, rewrite is
    P(true) for needs_rewrite, and same_order is P(true) for same_order, when they were asked."""
    base = {'intent': 'general', 'topic': 'none', 'order_action': 'status', 'return_reason': 'unknown',
            'opened': 'not_stated', 'escalation_reason': 'other', 'skin_type': 'not_stated', 'hair_type': 'not_stated',
            'sensitivity': 'not_stated', 'contact_preference': 'not_stated'}
    base.update(choices)
    conf = base.pop('confidence', 0.95) if 'confidence' in base else 0.95
    answers = {k: SimpleNamespace(choice=v, confidence=conf) for k, v in base.items()}
    answers['personal_fact'] = _noul(personal_fact)
    if reply is not None:
        answers['reply_to_prompt'] = _noul(reply)
    if dispute is not None:
        answers['disputes_answer'] = _noul(dispute)
    if rewrite is not None:
        answers['needs_rewrite'] = _noul(rewrite)
    if same_order is not None:
        answers['same_order'] = _noul(same_order)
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


def _turn(question, awaiting=None, order_id='', history=()):
    return {'question': question, 'thread_id': 't', 'history': list(history), 'awaiting': awaiting, 'order_id': order_id}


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


@pytest.mark.parametrize('action,topic', [('status', 'shipping'), ('cancel', 'cancellation'),
                                          ('modify_phone', 'cancellation'), ('other', 'none')])
def test_a_continued_request_gets_the_topic_of_its_action(action, topic, strict, fakes, monkeypatch):
    _scripted(monkeypatch, _ans(reply=0.95))
    out = r.router(_turn('BO-100004', {'action': action, 'need': 'order_id', 'order_id': None}))
    assert (out['order_action'], out['topic']) == (action, topic)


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


# Disputes: the customer disagrees with the assistant's last reply, so the case goes to a human

REFUSAL = ('Wrong-item claims must be reported within 48 hours of delivery. Order BO-100009 was delivered '
           '20 days ago, so it can no longer be claimed.')
AFTER_REFUSAL = [{'role': 'user', 'content': 'I got the wrong item in BO-100009'},
                 {'role': 'assistant', 'content': REFUSAL}]


def test_dispute_question_is_sent_only_after_an_assistant_reply(strict, fakes, monkeypatch):
    sent = _scripted(monkeypatch, _ans(intent='general'))
    r.router(_turn('hello'))
    r.router(_turn('hello', history=[{'role': 'user', 'content': 'hi'}]))
    r.router(_turn('you sure?', history=AFTER_REFUSAL))
    assert 'disputes_answer' not in sent[0] and 'disputes_answer' not in sent[1]
    question = sent[2]['disputes_answer']
    assert question['type'] == 'noul' and 'Wrong-item claims must be reported' in question['instructions']


@pytest.mark.parametrize('mode', ['decision', 'decision_only'])
def test_a_dispute_goes_to_escalation_as_an_offer(mode, fakes, monkeypatch):
    monkeypatch.setattr(settings, 'router_provider', mode)
    # Low intent confidence: the dispute still wins, with no LLM fallback.
    _scripted(monkeypatch, _ans(intent='returns', return_reason='wrong_item', confidence=0.3, dispute=0.9))
    out = r.router(_turn('No it was delivered yesterday only', order_id='BO-100009', history=AFTER_REFUSAL))
    assert (out['intent'], out['escalation_reason'], out['order_id']) == ('escalation', 'complaint', 'BO-100009')
    assert (out['escalation']['reason'], out['escalation']['offer']) == ('complaint', True)
    assert 'Wrong-item claims must be reported' in out['escalation']['summary']
    assert 'No it was delivered yesterday only' in out['escalation']['summary']
    assert r.route(out) == 'escalation_agent' and not fakes.llm.calls


DISPUTE_OFFER = {'action': 'dispute', 'need': 'confirm', 'order_id': 'BO-100009',
                 'summary': "Customer disputes: 'Wrong-item claims…'. Customer said: 'No it was yesterday'"}
AFTER_OFFER = [*AFTER_REFUSAL, {'role': 'user', 'content': 'No it was yesterday'},
               {'role': 'assistant', 'content': 'Would you like me to raise a ticket?'}]


def test_the_offer_question_asks_whether_the_customer_accepts(strict, fakes, monkeypatch):
    sent = _scripted(monkeypatch, _ans(reply=0.9))
    r.router(_turn('yes please', DISPUTE_OFFER, 'BO-100009', history=AFTER_OFFER))
    assert 'offered to raise a ticket' in sent[0]['reply_to_prompt']['instructions']


@pytest.mark.parametrize('answers', [_ans(reply=0.9), _ans(reply=0.2, dispute=0.9)], ids=['accepts', 'insists'])
def test_accepting_or_insisting_opens_the_ticket_with_the_saved_summary(answers, strict, fakes, monkeypatch):
    _scripted(monkeypatch, answers)
    out = r.router(_turn('yes please', DISPUTE_OFFER, 'BO-100009', history=AFTER_OFFER))
    assert (out['intent'], out['order_id'], out['awaiting']) == ('escalation', 'BO-100009', None)
    assert out['escalation'] == {'reason': 'complaint', 'summary': DISPUTE_OFFER['summary']}


def test_declining_the_offer_routes_normally(strict, fakes, monkeypatch):
    _scripted(monkeypatch, _ans(intent='policy', topic='returns', reply=0.1, dispute=0.1))
    out = r.router(_turn('no thanks, what is the return window?', DISPUTE_OFFER, 'BO-100009', history=AFTER_OFFER))
    assert (out['intent'], out['escalation'], out['awaiting']) == ('policy', None, None)


def test_no_dispute_routes_normally(strict, fakes, monkeypatch):
    _scripted(monkeypatch, _ans(intent='policy', topic='returns', dispute=0.1))
    out = r.router(_turn('what is the return window for sealed items?', history=AFTER_REFUSAL))
    assert out['intent'] == 'policy' and out['escalation'] is None


def test_an_awaited_reply_wins_over_a_dispute(strict, fakes, monkeypatch):
    history = [{'role': 'assistant', 'content': 'What is the new phone number?'}]
    _scripted(monkeypatch, _ans(reply=0.9, dispute=0.9))
    out = r.router(_turn('98200 11223', PHONE_VALUE, 'BO-100001', history=history))
    assert (out['intent'], out['order_action'], out['escalation']) == ('order', 'modify_phone', None)


def test_the_router_event_records_the_dispute_flag(strict, fakes, monkeypatch):
    logged = []
    monkeypatch.setattr(r, 'event', lambda tid, kind, detail: logged.append(detail))
    _scripted(monkeypatch, _ans(dispute=0.9))
    out = r.router(_turn('you sure?', history=AFTER_REFUSAL))
    assert logged[-1]['disputes_answer'] is True
    assert 'disputes_answer' not in out  # a per-turn signal, not saved in the graph state


# Follow-ups that need earlier messages to make sense, so knowledge_agent rewrites them before searching

AFTER_PRODUCTS = [{'role': 'user', 'content': 'What products do you sell?'},
                  {'role': 'assistant', 'content': 'We sell six grooming essentials, including the Refreshing Body Wash.'}]


def test_rewrite_question_is_sent_only_when_there_are_earlier_messages(strict, fakes, monkeypatch):
    sent = _scripted(monkeypatch, _ans(intent='product'))
    r.router(_turn('what products do you sell?'))
    r.router(_turn('how much is it?', history=AFTER_PRODUCTS))
    assert 'needs_rewrite' not in sent[0]
    assert sent[1]['needs_rewrite'] is r.REWRITE_QUESTION and r.REWRITE_QUESTION['type'] == 'noul'


@pytest.mark.parametrize('p,expected', [(0.9, True), (r.REWRITE_THRESHOLD, True), (r.REWRITE_THRESHOLD - 0.01, False)])
def test_needs_rewrite_follows_the_threshold(p, expected, strict, fakes, monkeypatch):
    _scripted(monkeypatch, _ans(intent='product', rewrite=p))
    assert r.router(_turn('how much is it?', history=AFTER_PRODUCTS))['needs_rewrite'] is expected


def test_a_missing_rewrite_answer_means_no_rewrite(strict, fakes, monkeypatch):
    _scripted(monkeypatch, _ans(intent='product'))
    assert r.router(_turn('how much is it?', history=AFTER_PRODUCTS))['needs_rewrite'] is False


@pytest.mark.parametrize('history,expected', [([], False), (AFTER_PRODUCTS, True)], ids=['first message', 'follow-up'])
def test_the_llm_router_flag_is_kept_only_with_earlier_messages(history, expected, fakes, monkeypatch):
    monkeypatch.setattr(settings, 'router_provider', 'llm')
    logged = []
    monkeypatch.setattr(r, 'event', lambda tid, kind, detail: logged.append(detail))
    fakes.llm.structured(RouterDecision, RouterDecision(intent='product', needs_rewrite=True))
    out = r.router(_turn('how much is it?', history=history))
    assert out['needs_rewrite'] is expected and logged[-1]['needs_rewrite'] is expected


# Profile choices and the personal-fact gate, asked in the same Decisions call

def test_every_call_asks_the_profile_questions(strict, fakes, monkeypatch):
    sent = _scripted(monkeypatch, _ans())
    r.router(_turn('hello'))
    assert {'skin_type', 'hair_type', 'sensitivity', 'contact_preference', 'personal_fact'} <= set(sent[0])
    assert sent[0]['personal_fact']['type'] == 'noul'
    assert all('not_stated' in sent[0][k]['criteria'] for k in r.PROFILE_KEYS)


def test_a_confident_profile_choice_is_returned_for_memory(strict, fakes, monkeypatch):
    _scripted(monkeypatch, _ans(intent='product', skin_type='oily', contact_preference='whatsapp'))
    out = r.router(_turn('I have oily skin, message me on WhatsApp'))
    assert out['profile_update'] == {'skin_type': 'oily', 'contact_preference': 'whatsapp'}
    assert out['personal_fact'] is False and not fakes.llm.calls


def test_a_low_confidence_profile_choice_is_dropped_even_in_decision_only(strict, fakes, monkeypatch):
    _scripted(monkeypatch, _ans(intent='product', skin_type='oily', confidence=0.6))
    out = r.router(_turn('is it ok for oily skin?'))
    assert out['intent'] == 'product' and out['profile_update'] == {}


def test_not_stated_saves_nothing(strict, fakes, monkeypatch):
    _scripted(monkeypatch, _ans(intent='product'))
    assert r.router(_turn('is the face wash okay for oily skin?'))['profile_update'] == {}


def test_the_personal_fact_gate(strict, fakes, monkeypatch):
    _scripted(monkeypatch, _ans(personal_fact=0.8))
    assert r.router(_turn("Hi, I'm Sid"))['personal_fact'] is True
    _scripted(monkeypatch, _ans(personal_fact=0.3))
    assert r.router(_turn("What's my name?"))['personal_fact'] is False


def test_missing_profile_answers_are_ignored(strict, fakes, monkeypatch):
    answers = _ans(intent='policy')
    for key in ('skin_type', 'hair_type', 'sensitivity', 'contact_preference', 'personal_fact'):
        del answers[key]
    _scripted(monkeypatch, answers)
    out = r.router(_turn('what is the return window?'))
    assert (out['intent'], out['profile_update'], out['personal_fact']) == ('policy', {}, False)


def test_an_unknown_profile_choice_is_ignored(strict, fakes, monkeypatch):
    _scripted(monkeypatch, _ans(intent='product', skin_type='scaly'))
    out = r.router(_turn('hmm'))
    assert (out['intent'], out['profile_update']) == ('product', {})


def test_an_awaited_reply_carries_no_profile_data(strict, fakes, monkeypatch):
    _scripted(monkeypatch, _ans(reply=0.9, skin_type='oily', personal_fact=0.9))
    out = r.router(_turn('98200 11223', PHONE_VALUE, 'BO-100001'))
    assert out['order_action'] == 'modify_phone'
    assert (out['profile_update'], out['personal_fact']) == ({}, False)


def test_the_router_event_names_profile_fields_without_values(strict, fakes, monkeypatch):
    logged = []
    monkeypatch.setattr(r, 'event', lambda tid, kind, detail: logged.append((kind, detail)))
    _scripted(monkeypatch, _ans(intent='product', skin_type='oily', personal_fact=0.9))
    r.router(_turn('I have oily skin and I am allergic to menthol'))
    [(kind, detail)] = logged
    assert (detail['profile_fields'], detail['personal_fact']) == (['skin_type'], True)
    assert 'oily' not in str(detail)


def test_when_decisions_defers_the_llm_profile_values_are_used(fakes, monkeypatch):
    _scripted(monkeypatch, _ans(intent='product', skin_type='dry', confidence=0.3))
    fakes.llm.structured(RouterDecision, RouterDecision(intent='product', skin_type='oily', personal_fact=True))
    out = r.router(_turn('I have oily skin'))
    assert (out['profile_update'], out['personal_fact']) == ({'skin_type': 'oily'}, True)


def test_profile_values_match_across_the_llm_router_decisions_and_memory():
    from typing import get_args
    from app.services.memory import CHOICES
    for key in r.PROFILE_KEYS:
        literal, _ = get_args(RouterDecision.model_fields[key].annotation)  # Literal[...] | None
        decisions = set(r.PROFILE_QUESTIONS[key]['criteria']) - {'not_stated'}
        assert set(get_args(literal)) == decisions == set(CHOICES[key]), key
