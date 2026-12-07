"""Knowledge base management and search."""

from __future__ import annotations

from typing import Any, Dict, List

from fastapi import APIRouter, File, HTTPException, Query, UploadFile

from backend.app.ai.knowledge_base import DocumentError, get_knowledge_base
from backend.app.core import config
from backend.app.schemas.copilot import KnowledgeDocument, KnowledgeSearchHit

router = APIRouter(prefix="/knowledge", tags=["Knowledge Base"])


@router.get("/status", response_model=Dict[str, Any])
def knowledge_status() -> Dict[str, Any]:
    """Index size and retrieval mode."""
    return get_knowledge_base().status()


@router.get("/documents", response_model=List[KnowledgeDocument])
def list_documents() -> List[Dict[str, Any]]:
    """List indexed documents."""
    return get_knowledge_base().documents()


@router.get("/search", response_model=List[KnowledgeSearchHit])
def search_documents(
    q: str = Query(..., min_length=2, max_length=500),
    k: int = Query(5, ge=1, le=20),
) -> List[Dict[str, Any]]:
    """Show which passages the copilot would retrieve for a query."""
    return [vars(hit) for hit in get_knowledge_base().search(q, k=k)]


@router.post("/documents", response_model=KnowledgeDocument, status_code=201)
def upload_document(file: UploadFile = File(..., description="A .md, .txt or .pdf file")) -> Dict[str, Any]:
    """Add a document to the knowledge base."""
    content = file.file.read(config.MAX_UPLOAD_BYTES + 1)
    try:
        return get_knowledge_base().add_upload(file.filename or "", content)
    except DocumentError as err:
        raise HTTPException(status_code=400, detail=str(err)) from err


@router.delete("/documents/{name}", status_code=204)
def delete_document(name: str) -> None:
    """Remove an uploaded document."""
    if not get_knowledge_base().delete_upload(name):
        raise HTTPException(status_code=404, detail="No uploaded document has that name.")
