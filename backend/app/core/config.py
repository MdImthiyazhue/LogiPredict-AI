"""Application configuration module for LogiPredict AI Backend.

Real environment variables win over values in the root ``.env`` file.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
load_dotenv(ROOT_DIR / ".env")


def _path(name: str, default: Path) -> Path:
    raw = os.getenv(name, "").strip()
    return Path(raw) if raw else default


# Application metadata
APP_NAME: str = "LogiPredict AI Backend"
APP_VERSION: str = "2.0.0"
APP_DESCRIPTION: str = "Intelligent Shipment Risk Prediction & Logistics Copilot API"

# Database. DATABASE_URL overrides the individual DB_* settings. When PostgreSQL cannot be
# reached, a local SQLite file is created and seeded from data/features/*.csv.
DATABASE_URL: str = os.getenv("DATABASE_URL", "")
DB_HOST: str = os.getenv("DB_HOST", "localhost")
DB_PORT: int = int(os.getenv("DB_PORT", "5432"))
DB_NAME: str = os.getenv("DB_NAME", "logipredict_db")
DB_USER: str = os.getenv("DB_USER", "postgres")
DB_PASSWORD: str = os.getenv("DB_PASSWORD", "")
SQLITE_PATH: Path = ROOT_DIR / "database" / "logipredict_local.db"

# Copilot LLM. LLM_PROVIDER: auto | anthropic | openai | google | groq | ollama | offline
# "auto" uses the first provider with an API key, then a running Ollama, then offline mode.
LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "auto").strip().lower() or "auto"
LLM_MODEL: str = os.getenv("LLM_MODEL", "").strip()
# Used when the main model is overloaded. Empty means the provider's default, if it has one.
LLM_BACKUP_MODEL: str = os.getenv("LLM_BACKUP_MODEL", "").strip()
LLM_TIMEOUT_SECONDS: float = float(os.getenv("LLM_TIMEOUT_SECONDS", "30"))
LLM_MAX_TOKENS: int = int(os.getenv("LLM_MAX_TOKENS", "4096"))
OPENAI_BASE_URL: str = os.getenv("OPENAI_BASE_URL", "").strip()
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip()
AGENT_MAX_TOOL_ROUNDS: int = int(os.getenv("AGENT_MAX_TOOL_ROUNDS", "5"))

# Retrieval
REPORTS_DIR: Path = ROOT_DIR / "reports"
KNOWLEDGE_DIR: Path = ROOT_DIR / "knowledge"
UPLOADS_DIR: Path = _path("KB_UPLOADS_DIR", KNOWLEDGE_DIR / "uploads")
VECTORSTORE_DIR: Path = _path("KB_VECTORSTORE_DIR", ROOT_DIR / ".cache" / "chroma")
EMBEDDING_CACHE_DIR: Path = _path("EMBEDDING_CACHE_DIR", ROOT_DIR / ".cache" / "fastembed")
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
# Set to an empty string to turn reranking off and save about a second per search.
RERANKER_MODEL: str = os.getenv("RERANKER_MODEL", "jinaai/jina-reranker-v1-tiny-en")
MAX_UPLOAD_BYTES: int = 10 * 1024 * 1024

# CORS Configuration
CORS_ORIGINS: List[str] = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000",
    ).split(",")
    if origin.strip()
]

# Model and Artifact Paths
MODEL_PATH: Path = ROOT_DIR / "models" / "catboost_champion.joblib"
BASELINE_PATH: Path = ROOT_DIR / "models" / "baseline_logistic_regression.joblib"
BENCHMARK_META_PATH: Path = ROOT_DIR / "models" / "phase_3_2_benchmark_metadata.json"
TEST_METRICS_PATH: Path = ROOT_DIR / "reports" / "phase_3_3_test_metrics.csv"
SUBGROUP_ANALYSIS_PATH: Path = ROOT_DIR / "reports" / "phase_3_3_subgroup_analysis.csv"
TEST_FEATURES_PATH: Path = ROOT_DIR / "data" / "features" / "test.csv"
DATA_DIR: Path = ROOT_DIR / "data"
