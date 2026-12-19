"""Pinecone policy retrieval and thread-isolated semantic memory. No offline fallback."""
import hashlib, time
from functools import lru_cache
from app.config import settings
DIM = 3072

@lru_cache(maxsize=1)
def client():
    from pinecone import Pinecone
    if not settings.pinecone_api_key:
        raise RuntimeError('PINECONE_API_KEY is required')
    return Pinecone(api_key=settings.pinecone_api_key)

def ensure_index():
    from pinecone import ServerlessSpec
    pc = client()
    if settings.pinecone_index not in pc.list_indexes().names():
        pc.create_index(name=settings.pinecone_index, dimension=DIM, metric='cosine',
                        spec=ServerlessSpec(cloud=settings.pinecone_cloud, region=settings.pinecone_region))
    for _ in range(60):
        info = pc.describe_index(settings.pinecone_index)
        if info.dimension != DIM:
            raise RuntimeError(f'Pinecone index has dimension {info.dimension}; expected {DIM}')
        if info.status.get('ready'):
            return pc.Index(settings.pinecone_index)
        time.sleep(2)
    raise RuntimeError('Pinecone index not ready within 120 seconds')

@lru_cache(maxsize=1)
def index():
    return ensure_index()

@lru_cache(maxsize=1)
def gemini_client():
    from google import genai
    if not settings.gemini_api_key:
        raise RuntimeError('GEMINI_API_KEY is required')
    return genai.Client(api_key=settings.gemini_api_key)

def embedding(text, task_type='RETRIEVAL_QUERY'):
    """task_type: 'RETRIEVAL_DOCUMENT' for stored text, 'RETRIEVAL_QUERY' for search queries."""
    from google.genai import types
    r = gemini_client().models.embed_content(
        model=settings.gemini_embed_model, contents=text,
        config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=DIM))
    vector = r.embeddings[0].values
    if len(vector) != DIM:
        raise RuntimeError('Embedding dimension mismatch')
    return vector

def seed_policies(docs):
    idx = index()
    for doc in docs:
        content = f"{doc['title']}\n{doc['body']}"
        idx.upsert(vectors=[{'id': str(doc['id']), 'values': embedding(content, 'RETRIEVAL_DOCUMENT'),
                             'metadata': {'text': content, 'title': doc['title']}}], namespace='company-policy')
    return {'indexed': len(docs), 'namespace': 'company-policy'}

def search_policies(question, top_k=4):
    result = index().query(vector=embedding(question), top_k=top_k, include_metadata=True,
                           namespace='company-policy')
    return [m.metadata['text'] for m in result.matches if m.metadata and m.metadata.get('text')]

def upsert_fact(thread_id, key, value):
    """Stable vector ID overwrites old preference when updated; scoped by thread."""
    text = f'{key}: {value}'
    vector_id = hashlib.sha256(f'{thread_id}:{key}'.encode()).hexdigest()
    index().upsert(vectors=[{'id': vector_id, 'values': embedding(text, 'RETRIEVAL_DOCUMENT'),
                             'metadata': {'text': text, 'thread_id': thread_id, 'key': key}}],
                   namespace='customer-memory')

def search_memories(thread_id, question, top_k=5):
    result = index().query(vector=embedding(question), top_k=top_k, include_metadata=True,
                           namespace='customer-memory', filter={'thread_id': {'$eq': thread_id}})
    return [m.metadata['text'] for m in result.matches if m.metadata and m.metadata.get('text')]
