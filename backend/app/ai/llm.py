"""Chat model selection.

The copilot works with any of the providers below. Without one it runs in offline mode,
where a rule-based planner picks the tools and answers are assembled from their output.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any, Dict, List, Optional

import httpx
from langchain_core.language_models import BaseChatModel

from backend.app.core import config

logger = logging.getLogger("logipredict.backend.llm")


@dataclass(frozen=True)
class Provider:
    label: str
    key_env: str
    default_model: str
    backup_model: str = ""


# Order matters: "auto" picks the first provider whose key is set.
PROVIDERS: Dict[str, Provider] = {
    "anthropic": Provider("Anthropic", "ANTHROPIC_API_KEY", "claude-opus-5-5"),
    "openai": Provider("OpenAI", "OPENAI_API_KEY", os.getenv("OPENAI_MODEL", "gpt-6-luna")),
    "google": Provider("Google Gemini", "GOOGLE_API_KEY", "gemini-flash-latest", "gemini-flash-lite-latest"),
    "groq": Provider("Groq", "GROQ_API_KEY", "openai/gpt-oss-120b"),
}


@dataclass(frozen=True)
class Selection:
    """The provider in use. ``provider`` is "offline" when no chat model is available."""
    provider: str
    model: Optional[str]
    label: str
    reason: str

    @property
    def is_offline(self) -> bool:
        return self.provider == "offline"


def _offline(reason: str) -> Selection:
    return Selection("offline", None, "Offline mode", reason)


_ollama_probe: tuple[float, list[str]] = (float("-inf"), [])


def _ollama_models() -> list[str]:
    """Names of locally installed Ollama models, or [] if it is not running (cached for 30s)."""
    global _ollama_probe
    checked_at, models = _ollama_probe
    if time.monotonic() - checked_at < 30:
        return models
    try:
        response = httpx.get(f"{config.OLLAMA_BASE_URL}/api/tags", timeout=1.0)
        response.raise_for_status()
        models = [m["name"] for m in response.json().get("models", []) if "embed" not in m["name"]]
    except (httpx.HTTPError, ValueError, KeyError):
        models = []
    _ollama_probe = (time.monotonic(), models)
    return models


def _has_key(name: str) -> bool:
    return bool(os.getenv(PROVIDERS[name].key_env, "").strip())


def select() -> Selection:
    """Decide which chat model to use from the current configuration."""
    wanted = config.LLM_PROVIDER
    if wanted == "offline":
        return _offline("LLM_PROVIDER is set to offline.")

    if wanted in PROVIDERS:
        provider = PROVIDERS[wanted]
        if not _has_key(wanted):
            return _offline(f"LLM_PROVIDER is {wanted} but {provider.key_env} is not set.")
        return Selection(wanted, config.LLM_MODEL or provider.default_model, provider.label, "Configured provider.")

    if wanted not in ("auto", "ollama"):
        return _offline(f"Unknown LLM_PROVIDER '{wanted}'.")

    if wanted == "auto":
        for name, provider in PROVIDERS.items():
            if _has_key(name):
                return Selection(name, config.LLM_MODEL or provider.default_model, provider.label, f"{provider.key_env} is set.")

    models = _ollama_models()
    if models:
        return Selection("ollama", config.LLM_MODEL or models[0], "Ollama (local)", "Ollama is running.")
    if wanted == "ollama":
        return _offline(f"Ollama has no models or is not running at {config.OLLAMA_BASE_URL}.")
    return _offline("No LLM API key is set and Ollama is not running.")


@lru_cache(maxsize=4)
def _build(provider: str, model: str) -> BaseChatModel:
    common: Dict[str, Any] = {"model": model, "max_retries": 1, "timeout": config.LLM_TIMEOUT_SECONDS}
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(max_tokens=config.LLM_MAX_TOKENS, **common)
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        # OpenAI's reasoning models only combine with tools on the Responses API, while
        # compatible servers usually implement Chat Completions alone.
        return ChatOpenAI(
            base_url=config.OPENAI_BASE_URL or None, use_responses_api=not config.OPENAI_BASE_URL, **common
        )
    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(**common)
    if provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(**common)
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        # A local model can take minutes to load before its first answer.
        timeout = max(config.LLM_TIMEOUT_SECONDS, 180.0)
        return ChatOllama(model=model, base_url=config.OLLAMA_BASE_URL, client_kwargs={"timeout": timeout})
    raise ValueError(f"Unknown provider {provider}")


def build_chat_model(selection: Selection) -> BaseChatModel:
    """Instantiate the LangChain chat model for a non-offline selection."""
    assert selection.model is not None
    return _build(selection.provider, selection.model)


COOLDOWN_SECONDS = 300
_failed_at: Dict[tuple[str, Optional[str]], float] = {}


def report_failure(selection: Selection) -> None:
    """Remember a failure so that the next questions do not wait for the same model."""
    _failed_at[(selection.provider, selection.model)] = time.monotonic()


def candidates(selection: Selection) -> List[Selection]:
    """The models to try in order. One that failed recently is tried last."""
    provider = PROVIDERS.get(selection.provider)
    # A model the user chose is only replaced by a backup the user chose.
    backup = config.LLM_BACKUP_MODEL or (provider.backup_model if provider and not config.LLM_MODEL else "")
    models = [selection]
    if backup and backup != selection.model:
        models.append(replace(selection, model=backup))

    def cooling(option: Selection) -> bool:
        failed_at = _failed_at.get((option.provider, option.model))
        return failed_at is not None and time.monotonic() - failed_at < COOLDOWN_SECONDS

    return sorted(models, key=cooling)


def explain_failure(err: Exception) -> str:
    """Why a request failed, without the exception text, which can contain request details."""
    code = next((c for c in (getattr(err, n, None) for n in ("status_code", "code")) if isinstance(c, int)), None)
    text = f"{type(err).__name__} {err}".lower()
    if code in (401, 403) or "api key not valid" in text or "api_key_invalid" in text:
        return "rejected the API key"
    if code == 429 or "resource_exhausted" in text or "rate limit" in text:
        return "has reached its usage limit"
    if code in (500, 502, 503, 504, 529) or "unavailable" in text or "timeout" in text or "timed out" in text:
        return "is overloaded or not responding"
    return f"request failed ({type(err).__name__})"


def describe() -> Dict[str, Any]:
    """Provider status for the UI. Never includes keys."""
    chosen = select()
    return {
        "mode": "offline" if chosen.is_offline else "llm",
        "provider": chosen.provider,
        "label": chosen.label,
        "model": chosen.model,
        "reason": chosen.reason,
    }
