"""Escalation agent: opens a ticket for BareONN's human team and tells the customer what happens next.

Reached from the router (the customer asked for it) or from another agent that hit something it must
not handle itself, which sets state['escalation'] = {'reason', 'summary'}. When the customer disputes an
answer, the router sets 'offer': True and this agent asks whether to raise a ticket before opening one.
"""
import rius
from app.db import create_escalation, event
from app.domain.rules import ESCALATION_PRIORITY, SUPPORT_CONTACT


def safety_reply(ticket, order_id):
    """POL-PROD-04 §5: the mandatory 4-step adverse reaction workflow. No diagnosis and no remedies."""
    details = ('the product name, the batch number printed on the bottle' if order_id else
               'your order ID (it looks like BO-100004), the product name, the batch number printed on the bottle')
    return ("I'm really sorry about this reaction. Please stop using the product right away and rinse the area "
            'gently with plain cool water. Please consult a dermatologist or doctor, and get urgent medical care '
            'immediately if you notice swelling of the face or lips, difficulty breathing or spreading hives.\n\n'
            f"I've raised a Priority 1 safety ticket ({ticket}) with our Quality & Safety Specialist. To help them, "
            f'please share {details}, the date you first used it and a short description of your symptoms. '
            'Verified reactions reported within 30 days of delivery qualify for a full refund with no pickup fee.\n\n'
            + SUPPORT_CONTACT)


REPLIES = {
    'lost_parcel': ("I'm sorry your parcel hasn't arrived. I've raised ticket {ticket} with our logistics desk, "
                    'who respond within 4 business hours. If the courier confirms the parcel is lost, BareONN sends '
                    'a free replacement or a full refund, including any shipping fee.'),
    'refund_delay': ("I've raised ticket {ticket} with our finance desk, who respond within 4 business hours. "
                     'They will share the UTR or ARN reference so you can trace the refund with your bank.'),
    'complaint': "I'm sorry about this. I've raised ticket {ticket} so a specialist can review it within 4 business hours.",
    'address_update': ("Your order already has a shipping label, so I can't change the address myself. I've raised "
                       'ticket {ticket} for our team to request the change with the courier. This takes about 24 hours '
                       'and is not guaranteed once the parcel is out for delivery.'),
}
DEFAULT_REPLY = "I've passed this conversation to our human support team (ticket {ticket}). A specialist will follow up."
# The customer disagreed with the last answer: ask before opening a ticket (the router reads the reply next turn).
OFFER_REPLY = ("I can only go by what our records show. If that doesn't look right, I can pass this to a specialist "
               'to check. Would you like me to raise a ticket?')


def reply(reason, ticket, created, order_id):
    if not created:
        return (f"Thanks, I've added this to your open ticket {ticket}. A specialist will follow up. "
                + SUPPORT_CONTACT)
    if reason == 'safety':
        return safety_reply(ticket, order_id)
    return REPLIES.get(reason, DEFAULT_REPLY).format(ticket=ticket) + ' ' + SUPPORT_CONTACT


@rius.observe
def escalation_agent(s):
    handoff = s.get('escalation') or {}
    reason = handoff.get('reason') or s.get('escalation_reason') or 'other'
    if reason not in ESCALATION_PRIORITY:
        reason = 'other'
    order_id = s.get('order_id') or None
    if handoff.get('offer'):
        event(s['thread_id'], 'escalation_offered', {'reason': reason, 'order_id': order_id})
        return {'answer': OFFER_REPLY, 'awaiting': {'action': 'dispute', 'need': 'confirm', 'order_id': order_id,
                                                    'summary': handoff.get('summary') or s['question']}}
    t = create_escalation(s['thread_id'], order_id, reason, ESCALATION_PRIORITY[reason],
                          handoff.get('summary') or s['question'])
    event(s['thread_id'], 'escalation_created' if t['created'] else 'escalation_updated',
          {'ticket': t['ticket'], 'reason': reason, 'priority': ESCALATION_PRIORITY[reason], 'order_id': order_id})
    return {'answer': reply(reason, t['ticket'], t['created'], order_id)}
