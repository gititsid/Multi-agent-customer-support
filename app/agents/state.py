"""Graph state shared by every node. Each node returns only the keys it changes."""
from typing import TypedDict


class State(TypedDict, total=False):
    # Turn input
    question: str
    thread_id: str
    customer_id: str | None  # the signed-in customer (from the session cookie), None for a guest
    customer_name: str | None  # the name on their account, from the same cookie
    # db.turn_context() result when /api/chat already loaded it to check a follow-up's owner; load_memory reuses
    # it and clears it, so it is never kept in the checkpoint.
    turn_context: dict | None
    # Router decision. order_id carries over to later turns when a message names no order.
    intent: str
    topic: str
    order_id: str
    # Text written like an order ID but with the wrong number of digits ("BO-10007") in an order or return request;
    # order_id is then empty and the agent asks the customer to check it. Reset every turn.
    unreadable_order_id: str | None
    order_action: str | None
    new_value: str | None
    return_reason: str | None
    opened: bool | None
    escalation_reason: str | None
    # The message only makes sense with earlier turns ("how much is it?"), so knowledge_agent rewrites it into a
    # standalone search query before embedding. Always False on a thread's first message.
    needs_rewrite: bool
    # Context and results for the current turn
    profile: dict  # this thread's memory (app.services.memory.normalise), loaded first
    summary_due: bool  # enough old messages are waiting for the background task to update the summary
    history: list[dict]  # earlier messages of this thread, oldest first ({'role', 'content'})
    order: dict | None
    passages: list[dict]
    escalation: dict | None  # {'reason', 'summary'} when an agent hands the case to a human
    pending_action: dict | None  # {'action_type', 'order_id', 'amount', 'summary', 'payload'} awaiting approval
    # {'action', 'need': 'order_id' | 'value', 'order_id'} when order_agent asked the customer for a detail. When it
    # listed a signed-in customer's orders and asked which one, also 'choices' (the listed order IDs, in list order)
    # and, if the request already had a valid new value, 'new_value'. returns_agent uses {'action': 'return',
    # 'need': 'order_id', 'order_id': None} the same way, also keeping 'return_reason' and 'opened' when given. Or
    # {'action': 'dispute', 'need': 'confirm', 'order_id', 'summary'} when escalation_agent offered a ticket.
    # Saved in the checkpoint; the router reads it on the next turn and then clears it.
    awaiting: dict | None
    # Set by the router for the background memory update: profile choices stated in this message
    # ({'skin_type': 'oily', ...}) and whether it states another personal fact for the memory model.
    profile_update: dict
    personal_fact: bool
    decision: str
    answer: str
