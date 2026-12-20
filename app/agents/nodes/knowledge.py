"""Knowledge agent: answers product, policy and general questions from the PDF knowledge base."""
import rius
from app.agents import prompts
from app.config import settings
from app.db import event, history
from app.services.llm import respond
from app.services.vectorstore import search_knowledge

PROMPTS = {'policy': prompts.POLICY, 'product': prompts.PRODUCT, 'general': prompts.GENERAL}
NOT_FOUND = ('I could not find a relevant BareONN policy in the knowledge base. '
             'You can ask me to connect you with a human specialist.')


def format_passages(passages):
    return '\n\n'.join(f'[{n}] {p["text"]}' for n, p in enumerate(passages, 1))


def format_sources(passages, limit=3):
    """'Sources: Title (§a; §b); Other title (§c)' for the top passages, grouped by document."""
    grouped = {}
    for p in passages[:limit]:
        sections = grouped.setdefault(p['title'], [])
        if p['section'] not in sections: sections.append(p['section'])
    return 'Sources: ' + '; '.join(f"{title} ({'; '.join('§' + s for s in sections)})" for title, sections in grouped.items())


def customer_notes(s):
    return '\n'.join(f'- {m}' for m in s.get('memories') or []) or '(none)'


@rius.observe
def knowledge_agent(s):
    q, tid = s['question'], s['thread_id']
    intent = s.get('intent') if s.get('intent') in PROMPTS else 'general'
    topic = s.get('topic') or 'none'
    if intent == 'product' and topic == 'none':
        topic = 'product'
    # Small talk and memory questions don't need retrieval; policy and product questions always do.
    passages = search_knowledge(q, topic) if intent != 'general' or topic != 'none' else []
    event(tid, 'knowledge_agent', {'intent': intent, 'topic': topic, 'source': f'pinecone:{settings.kb_namespace}',
                                   'sections': [p['section'] for p in passages]})
    if intent != 'general' and not passages:
        return {'passages': [], 'answer': NOT_FOUND}

    parts = [f'Customer notes (facts the customer shared earlier in this conversation):\n{customer_notes(s)}']
    if intent == 'general':
        prior = [m for m in history(tid, limit=11) if m['content'] != q][-10:]
        parts.append(f'Recent conversation (oldest first):\n{prompts.transcript(prior)}')
    if passages:
        parts.append(f'Passages:\n{format_passages(passages)}')
    parts.append(f'Customer question:\n{q}')
    answer = respond(PROMPTS[intent], '\n\n'.join(parts))
    if passages:
        answer = f'{answer}\n\n{format_sources(passages)}'
    return {'passages': passages, 'answer': answer}
