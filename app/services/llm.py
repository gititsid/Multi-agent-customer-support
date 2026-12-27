from functools import lru_cache
from langchain_core.messages import SystemMessage, HumanMessage
from app.config import settings

@lru_cache(maxsize=1)
def chat_model():
    provider = settings.llm_provider.lower()
    if provider == 'groq':
        from langchain_groq import ChatGroq
        if not settings.groq_api_key:
            raise ValueError("Set GROQ_API_KEY in .env")
        return ChatGroq(model=settings.groq_model, api_key=settings.groq_api_key, temperature=0)
    if provider == 'gemini':
        from langchain_google_genai import ChatGoogleGenerativeAI
        if not settings.gemini_api_key:
            raise ValueError("Set GEMINI_API_KEY in .env")
        # Gemini 3.x ignores temperature (fixed at 1.0); Flash-Lite defaults to the MINIMAL thinking level.
        return ChatGoogleGenerativeAI(model=settings.gemini_chat_model, api_key=settings.gemini_api_key)
    if provider == 'bedrock':
        from langchain_aws import ChatBedrock
        from app.services.aws_client import bedrock_runtime_client
        return ChatBedrock(model_id=settings.bedrock_chat_model, client=bedrock_runtime_client(),
                           region_name=settings.aws_region, model_kwargs={'temperature': 0})
    raise ValueError(f"Unknown LLM_PROVIDER '{settings.llm_provider}', use 'groq', 'gemini' or 'bedrock'")

@lru_cache(maxsize=1)
def memory_model():
    """The model for background memory updates (Gemini MEMORY_MODEL), whatever LLM_PROVIDER is."""
    from langchain_google_genai import ChatGoogleGenerativeAI
    if not settings.gemini_api_key:
        raise ValueError("Set GEMINI_API_KEY in .env")
    return ChatGoogleGenerativeAI(model=settings.memory_model, api_key=settings.gemini_api_key)

@lru_cache(maxsize=1)
def rewrite_model():
    """The model that rewrites follow-up questions into standalone search queries (Gemini REWRITE_MODEL),
    whatever LLM_PROVIDER is."""
    from langchain_google_genai import ChatGoogleGenerativeAI
    if not settings.gemini_api_key:
        raise ValueError("Set GEMINI_API_KEY in .env")
    return ChatGoogleGenerativeAI(model=settings.rewrite_model, api_key=settings.gemini_api_key)

def respond(system, question, model=None):
    """Ask `model` (default: the chat model) for a plain-text reply."""
    output = (model or chat_model()).invoke([SystemMessage(content=system), HumanMessage(content=question)]).content
    if isinstance(output, str):
        return output
    if isinstance(output, list):
        return ' '.join(x.get('text', '') for x in output if isinstance(x, dict)).strip()
    return str(output)

def structured(schema, system, question, model=None):
    """Ask `model` (default: the chat model) for an instance of the pydantic `schema`. Raises if the output does not validate."""
    output = (model or chat_model()).with_structured_output(schema).invoke(
        [SystemMessage(content=system), HumanMessage(content=question)])
    return output if isinstance(output, schema) else schema.model_validate(output)