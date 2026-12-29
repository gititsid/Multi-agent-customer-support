from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    aws_access_key_id: str = ''
    aws_secret_access_key: str = ''
    aws_session_token: str = ''
    aws_region: str = 'ap-southeast-2'
    bedrock_chat_model: str = 'amazon.nova-lite-v1:0'
    bedrock_embed_model: str = 'amazon.titan-embed-text-v2:0'

    llm_provider: str = 'gemini'  # 'groq', 'gemini' or 'bedrock'
    groq_api_key: str = ''
    groq_model: str = 'openai/gpt-oss-120b'
    gemini_api_key: str = ''
    gemini_chat_model: str = 'gemini-3.5-flash-lite'  # used when llm_provider is 'gemini'
    gemini_embed_model: str = 'gemini-embedding-001'
    memory_model: str = 'gemini-3.5-flash-lite'  # background memory updates, always on Gemini
    rewrite_model: str = 'gemini-3.5-flash-lite'  # rewrites follow-ups into standalone search queries, always on Gemini
    # 'llm' (structured chat call), 'decision' (Gemini Decisions API, LLM fallback) or 'decision_only' (no LLM)
    router_provider: str = 'llm'
    decision_model: str = 'gemini-decision-2'
    decision_min_confidence: float = 0.6  # 'decision' mode: below this the router falls back to the LLM
    memory_min_confidence: float = 0.7  # Decisions API profile choices below this are not saved, in every mode
    pinecone_api_key: str = ''
    pinecone_index: str = 'enterprise-multi-agent'
    kb_namespace: str = 'kb-v1'  # PDF knowledge base written by app.knowledge.ingest (memory lives in Postgres)
    pinecone_cloud: str = 'aws'
    pinecone_region: str = 'us-east-1'
    database_url: str = ''
    rius_api_key: str = ''
    rius_service_name: str = 'enterprise-multi-agent'
    rius_capture_content: bool = False
    enable_nemo: bool = True
    session_secret: str = ''  # signs the demo sign-in cookie; empty means a random secret for each server process
    session_https_only: bool = False  # true when served over HTTPS, so the cookie is never sent over plain HTTP
    model_config = SettingsConfigDict(env_file='.env', extra='ignore')

    
settings=Settings()