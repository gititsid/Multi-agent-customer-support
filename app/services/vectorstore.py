"""Pinecone index access and knowledge-base search. No offline fallback: a broken setup fails loudly."""
import time
from functools import lru_cache
from app.config import settings
from app.services import embeddings
from app.services.embeddings import DIM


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


def search_knowledge(question, topic=None, k=5):
    """Top-k passages from the PDF knowledge base as {text, title, section, score}.

    A topic other than 'none' becomes a metadata filter; if nothing matches it, the search is
    repeated across all topics with the same query vector.
    """
    vector = embeddings.embedding(question)
    flt = {'topic': {'$eq': topic}} if topic and topic != 'none' else None
    result = index().query(vector=vector, top_k=k, include_metadata=True, namespace=settings.kb_namespace, filter=flt)
    if flt and not result.matches:
        result = index().query(vector=vector, top_k=k, include_metadata=True, namespace=settings.kb_namespace, filter=None)
    return [{'text': m.metadata['text'], 'title': m.metadata.get('title', ''), 'section': m.metadata.get('section', ''),
             'score': m.score} for m in result.matches if m.metadata and m.metadata.get('text')]
