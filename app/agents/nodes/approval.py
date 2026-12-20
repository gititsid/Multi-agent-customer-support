"""Approval: pauses the graph until a human approves or rejects state['pending_action'], then applies it.

LangGraph re-runs this node from the top when it resumes, so record_action_request must be idempotent.
decide_action_request re-checks the policy against the current order before changing anything.
"""
import rius
from langgraph.types import interrupt
from app.db import decide_action_request, event, record_action_request

MONEY_NOTE = ' (Demo: only the order record was updated; no money was moved.)'
RECORD_NOTE = ' (Demo: only the order record was updated.)'


def approved_reply(action):
    oid, message = action['order_id'], action['payload']['message']
    if action['action_type'] == 'refund':
        return f'Good news: your request for order {oid} is approved. {message}{MONEY_NOTE}'
    if action['action_type'] == 'cancel':
        return f'Order {oid} is now cancelled. {message}{MONEY_NOTE}'
    return f'Done. {message}{RECORD_NOTE}'


def outcome_reply(action, result):
    if result['decision'] == 'approved':
        return approved_reply(action)
    if result['decision'] == 'rejected':
        return (f"A reviewer has not approved this request for order {action['order_id']}. If you think this is a "
                'mistake, I can connect you with a human specialist.')
    return result.get('message') or f"This request for order {action['order_id']} can no longer be completed."


@rius.observe
def approval(s):
    action, tid = s['pending_action'], s['thread_id']
    request_id = record_action_request(tid, action['order_id'], action['action_type'], action['amount'], action['payload'])
    decision = interrupt({'type': action['action_type'], 'request_id': request_id, 'order_id': action['order_id'],
                          'amount': action['amount'], 'summary': action['summary'],
                          'reason': 'A human reviewer must approve this request.'})
    approved = isinstance(decision, dict) and decision.get('approved') is True
    result = decide_action_request(request_id, approved)
    event(tid, 'approval_decision', {'request_id': request_id, 'type': action['action_type'],
                                     'order_id': action['order_id'], 'decision': result['decision']})
    return {'decision': result['decision'], 'answer': outcome_reply(action, result)}
