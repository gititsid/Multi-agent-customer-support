"""Pinecone index access and knowledge-base search. No offline fallback: a broken setup fails loudly."""
import logging
import threading
import time
from functools import lru_cache
from app.config import settings
from app.services import embeddings
from app.services.embeddings import DIM

# Pinecone closes a connection after 90 s without a request. A search after a longer pause then opens a new one,
# a TCP and TLS handshake to the index's region that added 1.5-2 s to the search in local testing.
# describe_index_stats uses no read units, and one a minute keeps the pooled connection open.
KEEP_WARM_SECONDS = 60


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


def _keep_warm(stop, interval):
    while True:
        try:
            index().describe_index_stats()
        except Exception as e:
            logging.getLogger(__name__).warning('Pinecone keep-warm request failed: %s: %s',
                                                type(e).__name__, str(e)[:200])
        if stop.wait(interval):
            return


def keep_warm(interval=KEEP_WARM_SECONDS):
    """Open the connection searches use now, then keep it open from a daemon thread. Set the returned event to stop."""
    stop = threading.Event()
    threading.Thread(target=_keep_warm, args=(stop, interval), name='pinecone-keep-warm', daemon=True).start()
    return stop


def search_knowledge(query, k=5):
    """Top-k passages from the whole PDF knowledge base as {text, title, section, score}.

    One unfiltered query. The router's topic is not used as a filter, because a fact can sit in another
    topic's document: product prices, for example, are in the Company Profile (topic 'company').
    """
    result = index().query(vector=embeddings.embedding(query), top_k=k, include_metadata=True,
                           namespace=settings.kb_namespace)
    return [{'text': m.metadata['text'], 'title': m.metadata.get('title', ''), 'section': m.metadata.get('section', ''),
             'score': m.score} for m in result.matches if m.metadata and m.metadata.get('text')]
