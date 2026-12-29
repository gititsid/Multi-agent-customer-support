"""Knowledge agent: answers product, policy and general questions from the PDF knowledge base.

When the router flags a follow-up (needs_rewrite), the rewrite model turns it into a standalone search query
before it is embedded. The answer prompt still gets the customer's own message and the recent conversation."""
import rius
from app.agents import prompts
from app.config import settings
from app.db import event
from app.services import llm
from app.services.llm import respond
from app.services.memory import HISTORY_LIMIT, profile_text
from app.services.vectorstore import search_knowledge

PROMPTS = {'policy': prompts.POLICY, 'product': prompts.PRODUCT, 'general': prompts.GENERAL}
# General replies only search for questions about BareONN or its products, so small talk and questions such as
# "do you know my name?" never end with Sources the answer didn't use.
GENERAL_SEARCH_TOPICS = ('company', 'product')
ANSWER_CONTEXT_MESSAGES = 6  # recent messages shown to product and policy answers
REWRITE_CONTEXT_MESSAGES = 6  # recent messages the query rewrite sees: the window the router judged the follow-up on
CITED_PASSAGES = 3  # top passages listed under Sources in the reply; the trace event logs this as `cited`
NOT_FOUND = ('I could not find a relevant BareONN policy in the knowledge base. '
             'You can ask me to connect you with a human specialist.')


def format_passages(passages):
    return '\n\n'.join(f'[{n}] {p["text"]}' for n, p in enumerate(passages, 1))


def format_sources(passages, limit=CITED_PASSAGES):
    """'Sources:' and the top passages grouped by document: each title on its own line, its sections indented
    below ('Sources:\\nTitle\\n  §a\\n  §b\\nOther title\\n  §c'). app.js styles this block in the chat."""
    grouped = {}
    for p in passages[:limit]:
        sections = grouped.setdefault(p['title'], [])
        if p['section'] not in sections: sections.append(p['section'])
    return 'Sources:' + ''.join(f'\n{title}' + ''.join(f'\n  §{s}' for s in sections) for title, sections in grouped.items())


def search_query(s):
    """The text to embed: a standalone rewrite when the router flagged a follow-up, otherwise the message itself.
    If the rewrite fails or comes back empty, the message is used and query_rewrite_fallback is logged."""
    q, tid = s['question'], s['thread_id']
    prior = list(s.get('history') or [])[-REWRITE_CONTEXT_MESSAGES:]
    if not (s.get('needs_rewrite') and prior):
        return q
    text = f'Earlier conversation (oldest first):\n{prompts.transcript(prior)}\n\nLatest customer message:\n{q}'
    try:
        # Looked up through the module so tests can replace the rewrite model.
        query = respond(prompts.REWRITE, text, model=llm.rewrite_model())
    except Exception as e:
        event(tid, 'query_rewrite_fallback', {'error_type': type(e).__name__, 'message': str(e)[:200]})
        return q
    query = ' '.join(query.split()).strip('"\'“”')
    if not query:
        event(tid, 'query_rewrite_fallback', {'error_type': 'empty_rewrite',
                                              'message': 'The rewrite model returned no text'})
        return q
    return query


@rius.observe
def knowledge_agent(s):
    q, tid = s['question'], s['thread_id']
    intent = s.get('intent') if s.get('intent') in PROMPTS else 'general'
    topic = s.get('topic') or 'none'
    if intent == 'product' and topic == 'none':
        topic = 'product'
    # Small talk and memory questions don't need retrieval; policy and product questions always do.
    searching = intent != 'general' or topic in GENERAL_SEARCH_TOPICS
    query = search_query(s) if searching else q
    passages = search_knowledge(query) if searching else []
    # Best match first, in the order of the [n] labels in the answer prompt. The passage text is not logged.
    detail = {'intent': intent, 'topic': topic, 'source': f'pinecone:{settings.kb_namespace}',
              'passages': [{'title': p['title'], 'section': p['section'], 'score': round(p['score'], 3)}
                           for p in passages],
              'cited': min(len(passages), CITED_PASSAGES), 'searched': searching,
              'needs_rewrite': bool(s.get('needs_rewrite')), 'query_rewritten': query != q}
    if searching and settings.rius_capture_content:
        detail['search_query'] = query  # customer text, so only with content capture on
    event(tid, 'knowledge_agent', detail)
    if intent != 'general' and not passages:
        return {'passages': [], 'answer': NOT_FOUND}

    parts = []
    if s.get('customer_name'):
        parts.append(f"Signed-in customer: {s['customer_name']} (the name on their BareONN account)")
    parts.append(f"Customer profile (what the customer told you in this conversation):\n{profile_text(s.get('profile'))}")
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
