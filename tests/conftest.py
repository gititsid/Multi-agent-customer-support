"""Test setup: no real cloud services, and only a disposable Postgres given by TEST_DATABASE_URL."""
import json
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
settings.router_provider = 'llm'  # tests queue fake LLM router outputs; Decisions tests opt in per test
settings.session_secret = 'test-session-secret'  # signs the sign-in cookie of every TestClient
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
def db_ready(db):
    """Alias of `db` for tests that import the app.db module under the name `db`."""
    return None


@pytest.fixture
def llm(monkeypatch):
    from app.services import llm as llm_module
    fake = FakeChatModel()
    monkeypatch.setattr(llm_module, 'chat_model', lambda: fake)
    return fake


@pytest.fixture
def memory_llm(monkeypatch):
    """The separate model behind background memory updates (llm.memory_model)."""
    from app.services import llm as llm_module
    fake = FakeChatModel()
    monkeypatch.setattr(llm_module, 'memory_model', lambda: fake)
    return fake


@pytest.fixture
def rewrite_llm(monkeypatch):
    """The separate model that rewrites follow-ups into standalone search queries (llm.rewrite_model)."""
    from app.services import llm as llm_module
    fake = FakeChatModel()
    monkeypatch.setattr(llm_module, 'rewrite_model', lambda: fake)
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
def fakes(llm, memory_llm, rewrite_llm, gemini, pinecone):
    return SimpleNamespace(llm=llm, memory_llm=memory_llm, rewrite_llm=rewrite_llm, gemini=gemini, index=pinecone)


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


def _run_turn(graph, thread, graph_input, user_msg=None):
    """Run the graph the way the API does: buffer events, then save messages and events in one write."""
    from app.db import buffer_events, finish_turn
    config = {'configurable': {'thread_id': thread}}
    with buffer_events() as buffered:
        graph.invoke(graph_input, config=config, durability='exit')
    state = graph.get_state(config)
    finish_turn(thread, buffered, user_msg=user_msg,
                assistant_msg=None if state.interrupts else state.values.get('answer', ''))
    return state


@pytest.fixture
def decide(graph):
    """Resume a paused thread the way /api/approve does and return the graph state snapshot."""
    from langgraph.types import Command

    def _decide(approved, thread='thread-1'):
        return _run_turn(graph, thread, Command(resume={'approved': approved}))

    return _decide


def _customer_name(customer_id):
    """The demo customer's name, which /api/chat takes from the sign-in cookie."""
    from app.db import DATA
    return {c['id']: c['name'] for c in json.loads((DATA / 'customers.json').read_text())}.get(customer_id)


@pytest.fixture
def ask(graph):
    """Run one turn the way /api/chat does and return the graph state snapshot. customer is the signed-in
    customer's ID (None for a guest); /api/chat's thread-owner check is tested through the API instead."""

    def _ask(question, thread='thread-1', customer=None):
        return _run_turn(graph, thread, {'question': question, 'thread_id': thread, 'customer_id': customer,
                                         'customer_name': _customer_name(customer)}, user_msg=question)

    return _ask
