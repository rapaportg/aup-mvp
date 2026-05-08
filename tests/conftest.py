"""Shared pytest fixtures for AUP test suite."""

import asyncio
import os
import pytest

# Force test storage to an in-memory SQLite DB
os.environ.setdefault("AUP_STORAGE_URL", "sqlite+aiosqlite:///:memory:")
os.environ.setdefault("AUP_PRINCIPAL_ID", "did:web:test")
os.environ.setdefault("AUP_LOG_LEVEL", "WARNING")


@pytest.fixture(scope="session")
def event_loop():
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
async def store(tmp_path):
    from aup.storage.graph_store import GraphStore
    url = f"sqlite+aiosqlite:///{tmp_path}/test.db"
    s = GraphStore(url)
    await s.init()
    return s
