"""Chunking, indexing, search and upload handling."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import List

import pytest
from langchain_core.embeddings import Embeddings

from backend.app.ai.knowledge_base import DocumentError, KnowledgeBase, split_document, tokenize


class HashEmbeddings(Embeddings):
    """Bag-of-words vectors: deterministic, and texts that share words are similar."""

    def __init__(self) -> None:
        self.embedded: List[str] = []

    def _vector(self, text: str) -> List[float]:
        vector = [0.0] * 256
        for token in tokenize(text):
            vector[int(hashlib.md5(token.encode()).hexdigest(), 16) % 256] += 1.0
        return vector if any(vector) else [1.0] * 256

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        self.embedded.extend(texts)
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._vector(text)


GUIDE = """# Carrier Guide

Intro paragraph that explains what this document is for.

## Cutoff times

Orders must be handed over before the noon cutoff to leave the same day.

## Claims

Damaged parcels must be reported within seven days with photographs.
"""


@pytest.fixture
def kb(tmp_path: Path) -> KnowledgeBase:
    guide = tmp_path / "docs" / "guide.md"
    guide.parent.mkdir()
    guide.write_text(GUIDE, encoding="utf-8")
    return KnowledgeBase([guide], tmp_path / "uploads", tmp_path / "store", HashEmbeddings(), reranker_model="")


def test_chunks_carry_their_heading(tmp_path: Path):
    path = tmp_path / "guide.md"
    path.write_text(GUIDE, encoding="utf-8")
    chunks = split_document(path, "docs/guide.md")
    claims = next(c for c in chunks if c.metadata["section"] == "Claims")
    assert claims.page_content.startswith("Carrier Guide\nClaims")
    assert claims.metadata["body"].startswith("Damaged parcels")


@pytest.mark.parametrize("mode", ["hybrid", "dense", "bm25", "reranked"])
def test_search_finds_the_right_section(kb: KnowledgeBase, mode):
    hits = kb.search("How do I report damaged parcels?", k=2, mode=mode)
    assert hits[0].section == "Claims"
    assert kb.status()["retrieval"] == "hybrid"


def test_only_changed_chunks_are_embedded(kb: KnowledgeBase, tmp_path: Path):
    kb.sync()
    embeddings = kb._embeddings
    count = len(embeddings.embedded)
    kb.sync()
    assert len(embeddings.embedded) == count

    (tmp_path / "docs" / "guide.md").write_text(GUIDE.replace("seven days", "ten days"), encoding="utf-8")
    kb.sync()
    assert len(embeddings.embedded) == count + 1
    assert "ten days" in kb.search("report damaged parcels", k=1)[0].text


def test_upload_is_searchable_until_deleted(kb: KnowledgeBase):
    document = kb.add_upload("pallets.txt", b"Wooden pallets need a heat treatment stamp for export to Australia.")
    assert document["uploaded"] and document["source"] == "uploads/pallets.txt"
    assert kb.search("heat treatment stamp for pallets", k=1)[0].source == "uploads/pallets.txt"

    assert kb.delete_upload("pallets.txt")
    assert all(h.source != "uploads/pallets.txt" for h in kb.search("heat treatment stamp for pallets", k=5))


@pytest.mark.parametrize("name", ["../../evil.md", "..\\..\\evil.md", "/etc/evil.md", "C:\\Windows\\evil.md"])
def test_upload_names_cannot_leave_the_folder(kb: KnowledgeBase, tmp_path: Path, name: str):
    kb.add_upload(name, b"Some perfectly ordinary text about shipping containers.")
    assert [p.name for p in (tmp_path / "uploads").iterdir()] == ["evil.md"]


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        ("tool.exe", b"MZ", "Only .md"),
        (".md", b"text", "Only .md"),
        ("empty.txt", b"   ", "No text"),
        ("broken.pdf", b"this is not a pdf", "could not be read"),
        ("huge.txt", b"x" * (10 * 1024 * 1024 + 1), "larger than"),
    ],
)
def test_bad_uploads_are_rejected_and_not_kept(kb: KnowledgeBase, tmp_path: Path, name, content, message):
    with pytest.raises(DocumentError, match=message):
        kb.add_upload(name, content)
    uploads = tmp_path / "uploads"
    assert not uploads.exists() or not list(uploads.iterdir())


def test_builtin_documents_cannot_be_deleted(kb: KnowledgeBase, tmp_path: Path):
    kb.sync()
    assert not kb.delete_upload("guide.md")
    assert not kb.delete_upload("../docs/guide.md")
    assert (tmp_path / "docs" / "guide.md").exists()


def test_keyword_search_still_works_without_embeddings(tmp_path: Path):
    class Broken(HashEmbeddings):
        def embed_documents(self, texts):
            raise RuntimeError("model unavailable")

    guide = tmp_path / "guide.md"
    guide.write_text(GUIDE, encoding="utf-8")
    kb = KnowledgeBase([guide], tmp_path / "uploads", tmp_path / "store", Broken(), reranker_model="")
    assert kb.search("damaged parcels", k=1)[0].section == "Claims"
    assert kb.status()["retrieval"] == "keyword only"
    assert "model unavailable" in kb.status()["error"]
