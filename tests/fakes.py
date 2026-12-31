"""In-memory stand-ins for the chat, memory and rewrite LLMs, Gemini embeddings and Pinecone. They never use the
network."""
import hashlib
import math
import re
from dataclasses import dataclass
from types import SimpleNamespace

DIM = 3072


def fake_vector(text, dim=DIM):
    """Deterministic bag-of-words vector, so texts that share words score higher on cosine similarity."""
    vec = [0.0] * dim
    for word in re.findall(r'[a-z0-9]+', text.lower()):
        vec[int(hashlib.sha256(word.encode()).hexdigest(), 16) % dim] += 1.0
    norm = math.sqrt(sum(v * v for v in vec))
    if not norm:
        vec[0] = 1.0
        return vec
    return [v / norm for v in vec]


def _cosine(a, b):
    return sum(x * y for x, y in zip(a, b))


class FakeGeminiClient:
    """Replaces google.genai.Client. Records every embed_content call."""

    def __init__(self):
        self.calls = []
        self.models = SimpleNamespace(embed_content=self._embed_content)

    def _embed_content(self, *, model, contents, config=None):
        texts = [contents] if isinstance(contents, str) else list(contents)
        self.calls.append({'model': model, 'texts': texts, 'task_type': getattr(config, 'task_type', None)})
        dim = getattr(config, 'output_dimensionality', None) or DIM
        return SimpleNamespace(embeddings=[SimpleNamespace(values=fake_vector(t, dim)) for t in texts])

    @property
    def texts_embedded(self):
        return sum(len(c['texts']) for c in self.calls)


def _matches(metadata, flt):
    if not flt:
        return True
    for key, cond in flt.items():
        if isinstance(cond, dict):
            unsupported = set(cond) - {'$eq'}
            if unsupported:
                raise NotImplementedError(f'FakeIndex does not support filter operators {unsupported}')
            if metadata.get(key) != cond['$eq']:
                return False
        elif metadata.get(key) != cond:
            return False
    return True


class FakeIndex:
    """Pinecone Index with upsert, query (with $eq filters), list(prefix), delete and describe_index_stats."""

    def __init__(self):
        self.namespaces = {}
        self.calls = []

    def describe_index_stats(self, **kwargs):
        # The app's keep-warm thread calls this; it touches no records, so it is not added to calls.
        return SimpleNamespace(dimension=DIM, total_vector_count=sum(map(len, self.namespaces.values())),
                               namespaces={ns: SimpleNamespace(vector_count=len(r)) for ns, r in self.namespaces.items()})

    def upsert(self, vectors, namespace=None, **kwargs):
        ns = self.namespaces.setdefault(namespace or '', {})
        for v in vectors:
            if any(value is None for value in (v.get('metadata') or {}).values()):
                raise ValueError('Pinecone rejects null metadata values')
            if len(v['values']) != DIM:
                raise ValueError(f"Vector dimension {len(v['values'])} does not match the index ({DIM})")
        for v in vectors:
            ns[v['id']] = {'values': list(v['values']), 'metadata': dict(v.get('metadata') or {})}
        self.calls.append(('upsert', namespace, [v['id'] for v in vectors]))
        return SimpleNamespace(upserted_count=len(vectors))

    def query(self, *, top_k, vector=None, namespace=None, filter=None, include_metadata=None, **kwargs):
        self.calls.append(('query', namespace, filter))
        records = self.namespaces.get(namespace or '', {})
        scored = sorted(((_cosine(vector, r['values']), vid, r) for vid, r in records.items()
                         if _matches(r['metadata'], filter)), key=lambda x: (-x[0], x[1]))
        return SimpleNamespace(matches=[
            SimpleNamespace(id=vid, score=score, metadata=dict(r['metadata']) if include_metadata else None)
            for score, vid, r in scored[:top_k]])

    def list(self, prefix=None, namespace=None, limit=100, **kwargs):
        ids = sorted(i for i in self.namespaces.get(namespace or '', {}) if i.startswith(prefix or ''))
        for start in range(0, len(ids), limit):
            yield ids[start:start + limit]

    def delete(self, ids=None, namespace=None, **kwargs):
        records = self.namespaces.get(namespace or '', {})
        for vid in ids or []:
            records.pop(vid, None)
        self.calls.append(('delete', namespace, list(ids or [])))

    def ids(self, namespace):
        return sorted(self.namespaces.get(namespace, {}))

    def metadata(self, namespace, vid):
        return self.namespaces[namespace][vid]['metadata']


def add_kb_chunk(index, vid, text, topic, title='BareONN Returns, Refunds & Hygiene Policy',
                 section='2. Standard Returns', namespace='kb-v1'):
    """Store a knowledge-base chunk shaped like the ones app.knowledge.ingest writes."""
    index.upsert(namespace=namespace, vectors=[{'id': vid, 'values': fake_vector(f'{title} — {section}\n\n{text}'),
                                                'metadata': {'doc_slug': vid.split('#')[0], 'title': title, 'topic': topic,
                                                             'section': section, 'text': f'{title} — {section}\n\n{text}'}}])


@dataclass
class Call:
    system: str
    user: str
    schema: type | None = None


def _split(messages):
    system = '\n'.join(str(m.content) for m in messages if getattr(m, 'type', '') == 'system')
    user = '\n'.join(str(m.content) for m in messages if getattr(m, 'type', '') != 'system')
    return system, user


class FakeChatModel:
    """Replaces ChatGroq/ChatBedrock.

    Queue plain replies with reply(...) and structured outputs with structured(Schema, ...).
    A queued item can be a value, an Exception (raised), or a callable that receives a Call.
    handle(Schema, fn) sets a responder that is used whenever that schema's queue is empty.
    """

    def __init__(self):
        self.calls = []
        self._replies = []
        self._structured = {}
        self._handlers = {}
        self.default_reply = 'Fake answer.'

    def reply(self, *items):
        self._replies.extend(items)
        return self

    def structured(self, schema, *items):
        self._structured.setdefault(schema, []).extend(items)
        return self

    def handle(self, schema, fn):
        self._handlers[schema] = fn
        return self

    def calls_for(self, schema):
        return [c for c in self.calls if c.schema is schema]

    @staticmethod
    def _resolve(item, call):
        if isinstance(item, BaseException):
            raise item
        return item(call) if callable(item) else item

    def invoke(self, messages, *args, **kwargs):
        call = Call(*_split(messages))
        self.calls.append(call)
        item = self._replies.pop(0) if self._replies else self.default_reply
        return SimpleNamespace(content=self._resolve(item, call))

    def with_structured_output(self, schema, **kwargs):
        model = self

        class _Runnable:
            def invoke(self, messages, *args, **kw):
                call = Call(*_split(messages), schema=schema)
                model.calls.append(call)
                queue = model._structured.get(schema) or []
                if queue:
                    return model._resolve(queue.pop(0), call)
                if schema in model._handlers:
                    return model._resolve(model._handlers[schema], call)
                try:
                    return schema()
                except Exception as e:
                    raise AssertionError(f'No fake {schema.__name__} response queued') from e

        return _Runnable()
