"""Gemini Decisions API: typed questions over text, answered with probabilities and no generated text."""
from functools import lru_cache
from app.config import settings


@lru_cache(maxsize=1)
def decisions_client():
    from google import genai
    if not settings.gemini_api_key:
        raise RuntimeError('GEMINI_API_KEY is required')
    return genai.Client(api_key=settings.gemini_api_key, http_options={'api_version': 'v1beta'})


def decide(text, questions):
    """Ask all `questions` ({name: {type, instructions, criteria}}) about `text` in one call. Returns {name: answer}."""
    result = decisions_client().decisions.create(model=settings.decision_model, input=text, questions=questions)
    return result.answers
