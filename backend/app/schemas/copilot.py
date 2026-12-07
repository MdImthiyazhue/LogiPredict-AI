"""Pydantic schemas for the copilot and knowledge base."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """One earlier turn of the conversation."""
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    """A question for the copilot with optional conversation history."""
    message: str = Field(..., min_length=1, max_length=4000, pattern=r"\S", description="User's question")
    history: List[ChatMessage] = Field(default_factory=list, max_length=50, description="Recent turns, oldest first")
    context_order_id: Optional[int] = Field(None, description="Order the user is currently viewing")


class DataReference(BaseModel):
    """A source cited in the answer as [number]."""
    number: int
    title: str
    source_type: Literal["document", "database", "shipment", "prediction"]
    content: str
    link: Optional[str] = None


class AgentStep(BaseModel):
    """A tool call the agent made while answering."""
    tool: str
    label: str
    args: Dict[str, Any]
    ok: bool
    sources: int
    sql: Optional[str] = None
    duration_ms: int


class ChatResponse(BaseModel):
    """Answer with its sources and the steps behind it."""
    reply: str
    query_executed: Optional[str] = None
    data_references: List[DataReference] = Field(default_factory=list)
    steps: List[AgentStep] = Field(default_factory=list)
    suggested_followups: List[str] = Field(default_factory=list)
    mode: Literal["llm_agent", "offline", "offline_fallback"]
    model: Optional[str] = None
    notice: Optional[str] = None
    disclaimer: str = "Answers are based on historical DataCo orders and project documents, not live carrier tracking."


class KnowledgeDocument(BaseModel):
    """A document in the knowledge base."""
    source: str
    title: str
    chunks: int
    characters: int
    uploaded: bool


class KnowledgeSearchHit(BaseModel):
    """A retrieved passage with its scores."""
    source: str
    title: str
    section: str
    text: str
    score: float
    similarity: Optional[float]
