"""Test configuration.

Environment variables are set before the application is imported so that tests never touch
the developer's database, uploads, vector store or LLM account, and never use the network.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

_TMP = Path(tempfile.mkdtemp(prefix="logipredict-tests-"))

os.environ.update({
    "DATABASE_URL": f"sqlite:///{(_TMP / 'test.db').as_posix()}",
    "LLM_PROVIDER": "offline",
    "LLM_MODEL": "",
    "LLM_BACKUP_MODEL": "",
    "KB_UPLOADS_DIR": str(_TMP / "uploads"),
    "KB_VECTORSTORE_DIR": str(_TMP / "chroma"),
    # An unknown model makes the app-level knowledge base run on keyword search alone.
    "EMBEDDING_MODEL": "none/keyword-search-only",
    "RERANKER_MODEL": "",
})


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient

    from backend.app.main import app

    with TestClient(app) as test_client:
        yield test_client
