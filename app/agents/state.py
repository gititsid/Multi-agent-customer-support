"""Graph state shared by every node. Each node returns only the keys it changes."""
from typing import TypedDict


class State(TypedDict, total=False):
    # Turn input
    question: str
    thread_id: str
    # Router decision. order_id carries over to later turns when a message names no order.
    intent: str
    topic: str
    order_id: str
    order_action: str | None
    new_value: str | None
    return_reason: str | None
    opened: bool | None
    escalation_reason: str | None
    # Context and results for the current turn
    memories: list[str]  # long-term memories for this thread, loaded first
    history: list[dict]  # earlier messages of this thread, oldest first ({'role', 'content'})
    order: dict | None
    passages: list[dict]
    escalation: dict | None  # {'reason', 'summary'} when an agent hands the case to a human
    pending_action: dict | None  # {'action_type', 'order_id', 'amount', 'summary', 'payload'} awaiting approval
    # {'action', 'need': 'order_id' | 'value', 'order_id'} when order_agent asked the customer for a detail.
    # Saved in the checkpoint; the router reads it on the next turn and then clears it.
    awaiting: dict | None
    decision: str
    answer: str
