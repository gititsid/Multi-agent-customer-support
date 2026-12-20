"""Gemini embeddings. Use RETRIEVAL_DOCUMENT for stored text and RETRIEVAL_QUERY for search queries."""
from functools import lru_cache
from app.config import settings

DIM = 3072
# Gemini caps one request at 20k input tokens (and a number of texts); stay well below both.
MAX_BATCH_TEXTS = 100
MAX_BATCH_CHARS = 40_000


@lru_cache(maxsize=1)
def gemini_client():
    from google import genai
    if not settings.gemini_api_key:
        raise RuntimeError('GEMINI_API_KEY is required')
    return genai.Client(api_key=settings.gemini_api_key)


def _embed(texts, task_type):
    from google.genai import types
    r = gemini_client().models.embed_content(
        model=settings.gemini_embed_model, contents=texts,
        config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=DIM))
    vectors = [e.values for e in r.embeddings]
    if len(vectors) != len(texts) or any(len(v) != DIM for v in vectors):
        raise RuntimeError('Embedding count or dimension mismatch')
    return vectors


def embedding(text, task_type='RETRIEVAL_QUERY'):
    return _embed([text], task_type)[0]


def embed_batch(texts, task_type='RETRIEVAL_DOCUMENT'):
    """Embed many texts in as few requests as the limits above allow, preserving order."""
    vectors, batch, size = [], [], 0
    for text in texts:
        if batch and (len(batch) == MAX_BATCH_TEXTS or size + len(text) > MAX_BATCH_CHARS):
            vectors += _embed(batch, task_type)
            batch, size = [], 0
        batch.append(text)
        size += len(text)
    if batch:
        vectors += _embed(batch, task_type)
    return vectors
