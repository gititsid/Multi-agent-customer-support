"""Test setup: no real cloud services, and only a disposable Postgres given by TEST_DATABASE_URL."""
import os
from types import SimpleNamespace

import psycopg
import pytest
from psycopg.conninfo import conninfo_to_dict

from app.config import settings
from tests.fakes import FakeChatModel, FakeGeminiClient, FakeIndex

TEST_DB = os.environ.get('TEST_DATABASE_URL', '')
_REAL_DB = settings.database_url

# Tests must never reach the real database or a paid API, even by accident.
settings.database_url = TEST_DB
settings.enable_nemo = False
settings.llm_provider = 'groq'
for _key in ('groq_api_key', 'gemini_api_key', 'pinecone_api_key', 'rius_api_key',
             'aws_access_key_id', 'aws_secret_access_key', 'aws_session_token'):
    setattr(settings, _key, '')


def _target(url):
    info = conninfo_to_dict(url)
    return info.get('host', ''), str(info.get('port', '5432')), info.get('dbname', '')


def pytest_configure(config):
    if TEST_DB and _REAL_DB and _target(TEST_DB) == _target(_REAL_DB):
        pytest.exit('TEST_DATABASE_URL points at DATABASE_URL. Tests truncate tables; use a disposable database.',
                    returncode=2)


@pytest.fixture
def db():
    """Empty every app table (LangGraph checkpoint tables excluded), then recreate and reseed."""
    if not TEST_DB:
        pytest.skip('TEST_DATABASE_URL is not set')
    from app.db import init
    with psycopg.connect(TEST_DB) as c:
        tables = [r[0] for r in c.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname='public' AND tablename NOT LIKE 'checkpoint%'")]
        if tables:
            c.execute('TRUNCATE ' + ', '.join(f'"{t}"' for t in tables))
    init()


@pytest.fixture
def llm(monkeypatch):
    from app.services import llm as llm_module
    fake = FakeChatModel()
    monkeypatch.setattr(llm_module, 'chat_model', lambda: fake)
    return fake


@pytest.fixture
def gemini(monkeypatch):
    from app.services import embeddings
    fake = FakeGeminiClient()
    monkeypatch.setattr(embeddings, 'gemini_client', lambda: fake)
    return fake


@pytest.fixture
def pinecone(monkeypatch):
    from app.services import vectorstore
    fake = FakeIndex()
    monkeypatch.setattr(vectorstore, 'index', lambda: fake)
    return fake


@pytest.fixture
def fakes(llm, gemini, pinecone):
    return SimpleNamespace(llm=llm, gemini=gemini, index=pinecone)


@pytest.fixture
def graph(db, fakes):
    from langgraph.checkpoint.memory import InMemorySaver
    from app.agents.graph import build
    return build(InMemorySaver())


@pytest.fixture
def client(db, fakes):
    """FastAPI TestClient. Startup runs for real against the test database, with fake cloud services."""
    from fastapi.testclient import TestClient
    from app import main
    with TestClient(main.app) as c:
        yield c


@pytest.fixture
def decide(graph):
    """Resume a paused thread the way /api/approve does and return the graph state snapshot."""
    from langgraph.types import Command
    from app.db import message

    def _decide(approved, thread='thread-1'):
        config = {'configurable': {'thread_id': thread}}
        graph.invoke(Command(resume={'approved': approved}), config=config)
        state = graph.get_state(config)
        if not state.interrupts:
            message(thread, 'assistant', state.values.get('answer', ''))
        return state

    return _decide


@pytest.fixture
def ask(graph):
    """Run one turn the way /api/chat does and return the graph state snapshot."""
    from app.db import message

    def _ask(question, thread='thread-1'):
        message(thread, 'user', question)
        config = {'configurable': {'thread_id': thread}}
        graph.invoke({'question': question, 'thread_id': thread}, config=config)
        state = graph.get_state(config)
        if not state.interrupts:
            message(thread, 'assistant', state.values.get('answer', ''))
        return state

    return _ask
