"""Copilot chat endpoints."""

from __future__ import annotations

import json
import logging
import queue
import threading
from typing import Any, Dict, Iterator, Optional

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from backend.app.ai import llm
from backend.app.ai.agent import answer
from backend.app.schemas.copilot import ChatRequest, ChatResponse

logger = logging.getLogger("logipredict.backend.copilot")

router = APIRouter(prefix="/copilot", tags=["AI Copilot"])


@router.get("/status", response_model=Dict[str, Any])
def copilot_status() -> Dict[str, Any]:
    """Which language model the copilot is using, and why."""
    return llm.describe()


@router.post("/chat", response_model=ChatResponse)
def copilot_chat(request: ChatRequest) -> ChatResponse:
    """Answer a question and return the complete response."""
    return answer(request)


@router.post("/stream")
def copilot_stream(request: ChatRequest) -> StreamingResponse:
    """Answer a question as server-sent events.

    Event types: ``tool_start``, ``tool_end``, ``token``, ``reset`` (discard everything streamed
    so far), ``final`` (a complete ChatResponse) and ``error``.
    """
    events: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()
    cancelled = threading.Event()

    def emit(event: Dict[str, Any]) -> None:
        if cancelled.is_set():
            raise InterruptedError("The client disconnected.")
        events.put(event)

    def work() -> None:
        try:
            events.put({"type": "final", "response": answer(request, emit).model_dump()})
        except InterruptedError:
            logger.info("Copilot request cancelled by the client.")
        except Exception:
            logger.exception("Copilot request failed.")
            events.put({"type": "error", "message": "The copilot could not answer. Check the backend log."})
        finally:
            events.put(None)

    def stream() -> Iterator[str]:
        threading.Thread(target=work, name="copilot", daemon=True).start()
        try:
            while (event := events.get()) is not None:
                yield f"data: {json.dumps(event, default=str)}\n\n"
        finally:
            cancelled.set()

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
