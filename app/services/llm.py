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
    if provider == 'bedrock':
        from langchain_aws import ChatBedrock
        from app.services.aws_client import bedrock_runtime_client
        return ChatBedrock(model_id=settings.bedrock_chat_model, client=bedrock_runtime_client(),
                           region_name=settings.aws_region, model_kwargs={'temperature': 0})
    raise ValueError(f"Unknown LLM_PROVIDER '{settings.llm_provider}', use 'groq' or 'bedrock'")

def respond(system, question):
    output = chat_model().invoke([SystemMessage(content=system), HumanMessage(content=question)]).content
    if isinstance(output, str):
        return output
    if isinstance(output, list):
        return ' '.join(x.get('text', '') for x in output if isinstance(x, dict)).strip()
    return str(output)

def structured(schema, system, question):
    """Ask the model for an instance of the pydantic `schema`. Raises if the output does not validate."""
    output = chat_model().with_structured_output(schema).invoke(
        [SystemMessage(content=system), HumanMessage(content=question)])
    return output if isinstance(output, schema) else schema.model_validate(output)