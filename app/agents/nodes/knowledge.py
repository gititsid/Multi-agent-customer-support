"""Knowledge agent: answers product, policy and general questions from the PDF knowledge base."""
import rius
from app.agents import prompts
from app.config import settings
from app.db import event
from app.services.llm import respond
from app.services.memory import HISTORY_LIMIT, profile_text
from app.services.vectorstore import search_knowledge

PROMPTS = {'policy': prompts.POLICY, 'product': prompts.PRODUCT, 'general': prompts.GENERAL}
ANSWER_CONTEXT_MESSAGES = 6  # recent messages shown to product and policy answers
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

    parts = [f"Customer profile (what the customer told you in this conversation):\n{profile_text(s.get('profile'))}"]
    summary = (s.get('profile') or {}).get('thread_summary')
    if summary:
        parts.append(f'Earlier conversation (summary):\n{summary}')
    # General replies answer "what did I tell you?", so they see the whole loaded window; product and policy
    # answers only need enough to resolve "it" or "that one".
    recent = HISTORY_LIMIT if intent == 'general' else ANSWER_CONTEXT_MESSAGES
    prior = list(s.get('history') or [])[-recent:]
    parts.append(f'Recent conversation (oldest first):\n{prompts.transcript(prior)}')
    if passages:
        parts.append(f'Passages:\n{format_passages(passages)}')
    parts.append(f'Customer question:\n{q}')
    answer = respond(PROMPTS[intent], '\n\n'.join(parts))
    if passages:
        answer = f'{answer}\n\n{format_sources(passages)}'
    return {'passages': passages, 'answer': answer}
