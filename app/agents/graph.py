"""Graph wiring only: which node runs after which. Node logic lives in router.py and nodes/."""
from langgraph.graph import StateGraph, START, END
from app.agents.state import State
from app.agents.router import ROUTES, router, route
from app.agents.nodes.approval import approval
from app.agents.nodes.escalation import escalation_agent
from app.agents.nodes.knowledge import knowledge_agent
from app.agents.nodes.memory import load_memory
from app.agents.nodes.orders import order_agent
from app.agents.nodes.out_of_scope import out_of_scope_agent
from app.agents.nodes.returns import returns_agent


def after_action(s):
    """Action agents either answer directly, ask a human to approve, or hand the case to escalation."""
    if s.get('pending_action'):
        return 'approval'
    if s.get('escalation'):
        return 'escalation_agent'
    return END


def build(checkpointer):
    g = StateGraph(State)
    for name, fn in [('load_memory', load_memory), ('router', router), ('knowledge_agent', knowledge_agent),
                     ('order_agent', order_agent), ('returns_agent', returns_agent), ('approval', approval),
                     ('escalation_agent', escalation_agent), ('out_of_scope_agent', out_of_scope_agent)]:
        g.add_node(name, fn)
    g.add_edge(START, 'load_memory')
    g.add_edge('load_memory', 'router')
    g.add_conditional_edges('router', route, sorted(set(ROUTES.values())))
    for name in ('order_agent', 'returns_agent'):
        g.add_conditional_edges(name, after_action, ['approval', 'escalation_agent', END])
    for name in ('approval', 'knowledge_agent', 'escalation_agent', 'out_of_scope_agent'):
        g.add_edge(name, END)
    return g.compile(checkpointer=checkpointer)
