"""Knowledge base for retrieval-augmented generation.

Documents are split along their headings, embedded locally with FastEmbed and stored in
Chroma. Queries run against both the vector index and a BM25 keyword index, the two rankings
are merged with reciprocal rank fusion, and a small cross-encoder re-orders the best
candidates. If a model cannot be loaded, retrieval continues without that stage.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

from backend.app.core import config

logger = logging.getLogger("logipredict.backend.knowledge_base")

# Reports about the data, the features and the models. Reports on how the application itself
# was built are left out because they only add noise to answers about shipments.
REPORT_SOURCES = (
    "eda_summary.md",
    "cleaning_report.md",
    "aggregation_report.md",
    "feature_engineering_report.md",
    "validation_report.md",
    "phase_2_7_integrity_audit.md",
    "phase_3_1_baseline_report.md",
    "phase_3_2_model_benchmark_report.md",
    "phase_3_3_final_test_report.md",
    "phase_3_4_integrity_audit.md",
)
# For files whose first heading is the product name rather than the subject.
TITLES = {"eda_summary.md": "Exploratory Data Analysis"}
UPLOAD_SUFFIXES = {".md", ".txt", ".pdf"}

CHUNK_SIZE = 1100
CHUNK_OVERLAP = 150
CANDIDATES = 20  # taken from each index before fusion
RRF_K = 60

# Passages below these values are unrelated to the question. scripts/evaluate_retrieval.py
# checks them against on-topic and off-topic questions.
MIN_RERANK_SCORE = 0.45
MIN_SIMILARITY = 0.60

RetrievalMode = Literal["reranked", "hybrid", "dense", "bm25"]

_STOPWORDS = frozenset(
    "a an and are as at be by did do does for from had has have how i in is it its me my of on or our should "
    "that the their there these this to was we were what when where which who why will with you your".split()
)


class DocumentError(ValueError):
    """An uploaded document cannot be accepted. The message is safe to show to the user."""


class LocalEmbeddings(Embeddings):
    """LangChain adapter for a FastEmbed ONNX model running on the CPU."""

    def __init__(self, model_name: str, cache_dir: Path) -> None:
        from fastembed import TextEmbedding

        cache_dir.mkdir(parents=True, exist_ok=True)
        self._model = TextEmbedding(model_name=model_name, cache_dir=str(cache_dir))

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [vector.tolist() for vector in self._model.embed(texts, batch_size=32)]

    def embed_query(self, text: str) -> List[float]:
        return next(iter(self._model.query_embed(text))).tolist()


class CrossEncoder:
    """Scores how well each passage answers a query, reading both together."""

    def __init__(self, model_name: str, cache_dir: Path) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model_name=model_name, cache_dir=str(cache_dir))

    def score(self, query: str, passages: List[str]) -> List[float]:
        # Batches are padded to their longest passage, so grouping similar lengths saves time.
        order = sorted(range(len(passages)), key=lambda i: len(passages[i]))
        raw = self._model.rerank(query, [passages[i] for i in order], batch_size=4)
        scores = [0.0] * len(passages)
        for i, logit in zip(order, raw):
            scores[i] = 1.0 / (1.0 + math.exp(-float(logit)))
        return scores


@dataclass(frozen=True)
class RetrievedChunk:
    """A passage returned for a query.

    ``score`` orders the results. ``similarity`` is the cosine similarity, or None when only the
    keyword index found the passage.
    """
    chunk_id: str
    source: str
    title: str
    section: str
    text: str
    score: float
    similarity: Optional[float]
    relevant: bool = True


def tokenize(text: str) -> List[str]:
    """Lowercase word tokens without stopwords, with plural endings folded for BM25."""
    words = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower().replace("_", " "))
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in words if w not in _STOPWORDS]


def _clean(text: str) -> str:
    """Remove markup that carries no meaning for search or reading."""
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"\[([^\]]+)\]\((?:file:|[^)]*)[^)]*\)", r"\1", text)
    text = re.sub(r"^\s*(?:-{3,}|\*{3,})\s*$", "", text, flags=re.MULTILINE)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _read(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        return "\n\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    return path.read_text(encoding="utf-8", errors="replace")


def _display_title(path: Path, text: str) -> str:
    if path.name in TITLES:
        return TITLES[path.name]
    heading = re.search(r"^#\s+(.+)$", text, flags=re.MULTILINE) if path.suffix.lower() == ".md" else None
    title = heading.group(1) if heading else path.stem.replace("_", " ")
    title = re.sub(r"[*`]", "", title).removeprefix("LogiPredict AI — ").strip()
    return title.title() if title.isupper() else title


def split_document(path: Path, source: str) -> List[Document]:
    """Split a file into chunks that each carry their heading path."""
    text = _clean(_read(path))
    if not text:
        return []
    title = _display_title(path, text)

    if path.suffix.lower() == ".md":
        splitter = MarkdownHeaderTextSplitter([("#", "h1"), ("##", "h2"), ("###", "h3"), ("####", "h4")])
        sections = splitter.split_text(text)
    else:
        sections = [Document(page_content=text)]

    pieces = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP).split_documents(sections)
    chunks: List[Document] = []
    for index, piece in enumerate(pieces):
        body = piece.page_content.strip()
        if len(re.sub(r"\W", "", body)) < 25:
            continue
        section = " > ".join(re.sub(r"[*`]", "", piece.metadata[h]) for h in ("h2", "h3", "h4") if piece.metadata.get(h))
        # The heading path is part of the indexed text, so a table under "Same Day" matches "same day".
        content = f"{title}\n{section}\n\n{body}" if section else f"{title}\n\n{body}"
        chunk_id = hashlib.sha1(f"{source}|{index}|{content}".encode()).hexdigest()
        chunks.append(Document(
            page_content=content,
            metadata={"chunk_id": chunk_id, "source": source, "title": title, "section": section, "body": body},
        ))
    return chunks


class KnowledgeBase:
    """Indexes the project reports, the operations guide and uploaded documents."""

    def __init__(
        self,
        files: Optional[Sequence[Path]] = None,
        uploads_dir: Optional[Path] = None,
        store_dir: Optional[Path] = None,
        embeddings: Optional[Embeddings] = None,
        reranker_model: Optional[str] = None,
    ) -> None:
        self._builtin = list(files) if files is not None else [
            *sorted(config.KNOWLEDGE_DIR.glob("*.md")),
            *(config.REPORTS_DIR / name for name in REPORT_SOURCES),
        ]
        self._uploads_dir = uploads_dir or config.UPLOADS_DIR
        self._store_dir = store_dir or config.VECTORSTORE_DIR
        self._embeddings = embeddings
        self._reranker_model = config.RERANKER_MODEL if reranker_model is None else reranker_model
        self._reranker: Optional[CrossEncoder] = None
        self._lock = threading.RLock()
        self._chunks: Dict[str, Document] = {}
        self._order: List[str] = []
        self._bm25: Optional[BM25Okapi] = None
        self._store: Any = None
        self._ready = False
        self._dense_error: Optional[str] = None

    # ------------------------------------------------------------------ indexing

    def _upload_files(self) -> List[Path]:
        if not self._uploads_dir.exists():
            return []
        return sorted(p for p in self._uploads_dir.iterdir() if p.is_file() and p.suffix.lower() in UPLOAD_SUFFIXES)

    def _open_store(self) -> None:
        if self._store is not None:
            return
        import chromadb
        from langchain_chroma import Chroma

        if self._embeddings is None:
            self._embeddings = LocalEmbeddings(config.EMBEDDING_MODEL, config.EMBEDDING_CACHE_DIR)
        self._store_dir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(
            path=str(self._store_dir), settings=chromadb.Settings(anonymized_telemetry=False)
        )
        # Vectors from different models are not comparable, so each model gets its own collection.
        slug = re.sub(r"[^a-z0-9]+", "-", config.EMBEDDING_MODEL.lower()).strip("-")
        self._store = Chroma(
            client=client,
            collection_name=f"kb-{slug}"[:60],
            embedding_function=self._embeddings,
            collection_metadata={"hnsw:space": "cosine"},
        )

    def sync(self) -> None:
        """Bring both indexes in line with the files on disk, embedding only what changed."""
        with self._lock:
            chunks: Dict[str, Document] = {}
            uploads = self._upload_files()
            for path in [*self._builtin, *uploads]:
                if not path.exists():
                    logger.warning("Knowledge base file is missing: %s", path)
                    continue
                source = f"uploads/{path.name}" if path in uploads else f"{path.parent.name}/{path.name}"
                try:
                    for chunk in split_document(path, source):
                        chunks[chunk.metadata["chunk_id"]] = chunk
                except Exception as err:
                    logger.warning("Skipping unreadable document %s: %s", path.name, err)

            self._chunks = chunks
            self._order = list(chunks)
            self._bm25 = BM25Okapi([tokenize(chunks[i].page_content) or ["-"] for i in self._order]) if chunks else None

            try:
                self._open_store()
                stored = set(self._store.get(include=[])["ids"])
                stale, new = list(stored - chunks.keys()), [i for i in self._order if i not in stored]
                if stale:
                    self._store.delete(ids=stale)
                if new:
                    self._store.add_documents([chunks[i] for i in new], ids=new)
                self._dense_error = None
                logger.info("Knowledge base ready: %d chunks (%d embedded, %d removed).", len(chunks), len(new), len(stale))
            except Exception as err:
                self._store = None
                self._dense_error = f"{type(err).__name__}: {err}"
                logger.warning("Vector search is unavailable, using keyword search only: %s", err)
            if self._reranker is None and self._reranker_model:
                try:
                    self._reranker = CrossEncoder(self._reranker_model, config.EMBEDDING_CACHE_DIR)
                except Exception as err:
                    logger.warning("Reranking is unavailable: %s", err)
            self._ready = True

    def ensure_ready(self) -> None:
        if not self._ready:
            with self._lock:
                if not self._ready:
                    self.sync()

    # ------------------------------------------------------------------ search

    def _dense(self, query: str) -> Dict[str, float]:
        """Chunk id to cosine similarity, best first."""
        hits = self._store.similarity_search_with_score(query, k=min(CANDIDATES, len(self._order)))
        return {doc.metadata["chunk_id"]: 1.0 - float(distance) for doc, distance in hits}

    def _keyword(self, query: str) -> List[str]:
        assert self._bm25 is not None
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:CANDIDATES]
        return [self._order[i] for i in ranked if scores[i] > 0]

    def _candidates(self, query: str, mode: RetrievalMode) -> List[RetrievedChunk]:
        """Merge the vector and keyword rankings with reciprocal rank fusion."""
        with self._lock:
            if not query.strip() or not self._chunks:
                return []
            dense = self._dense(query) if mode != "bm25" and self._store is not None else {}
            keyword = self._keyword(query) if mode != "dense" else []

            fused: Dict[str, float] = {}
            for ranking in (list(dense), keyword):
                for rank, chunk_id in enumerate(ranking):
                    if chunk_id in self._chunks:
                        fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank + 1)

            results = []
            for chunk_id in sorted(fused, key=lambda i: fused[i], reverse=True):
                meta = self._chunks[chunk_id].metadata
                results.append(RetrievedChunk(
                    chunk_id=chunk_id,
                    source=meta["source"],
                    title=meta["title"],
                    section=meta["section"],
                    text=meta["body"],
                    score=round(fused[chunk_id], 5),
                    similarity=round(dense[chunk_id], 4) if chunk_id in dense else None,
                ))
            return results

    def search(self, query: str, k: int = 5, mode: RetrievalMode = "reranked") -> List[RetrievedChunk]:
        """Return the ``k`` most relevant passages for a query."""
        self.ensure_ready()
        candidates = self._candidates(query, mode)
        if mode != "reranked" or self._reranker is None or not candidates:
            return [replace(c, relevant=c.similarity is None or c.similarity >= MIN_SIMILARITY) for c in candidates[:k]]
        # Done outside the lock because it is the slow part.
        shortlist = candidates[:max(CANDIDATES, k)]
        scores = self._reranker.score(query, [f"{c.title}\n{c.section}\n{c.text}" for c in shortlist])
        # Weak passages next to a strong one are noise even when they clear the absolute cutoff.
        cutoff = max(MIN_RERANK_SCORE, 0.85 * max(scores))
        rescored = [replace(c, score=round(s, 5), relevant=s >= cutoff) for c, s in zip(shortlist, scores)]
        return sorted(rescored, key=lambda c: c.score, reverse=True)[:k]

    # ------------------------------------------------------------------ documents

    def documents(self) -> List[Dict[str, Any]]:
        self.ensure_ready()
        with self._lock:
            grouped: Dict[str, Dict[str, Any]] = {}
            for chunk in self._chunks.values():
                meta = chunk.metadata
                entry = grouped.setdefault(meta["source"], {
                    "source": meta["source"],
                    "title": meta["title"],
                    "chunks": 0,
                    "characters": 0,
                    "uploaded": meta["source"].startswith("uploads/"),
                })
                entry["chunks"] += 1
                entry["characters"] += len(meta["body"])
            return list(grouped.values())

    def add_upload(self, filename: str, content: bytes) -> Dict[str, Any]:
        """Store and index a user document."""
        # Browsers may send a full path, and the name becomes a path on disk.
        name = re.sub(r"[^A-Za-z0-9._ -]+", "_", re.split(r"[\\/]", filename)[-1]).strip(" .")
        suffix = Path(name).suffix.lower()
        if suffix not in UPLOAD_SUFFIXES or not Path(name).stem:
            raise DocumentError("Only .md, .txt and .pdf files are supported.")
        if len(content) > config.MAX_UPLOAD_BYTES:
            raise DocumentError(f"The file is larger than {config.MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")

        with self._lock:
            self._uploads_dir.mkdir(parents=True, exist_ok=True)
            path = self._uploads_dir / name
            if path.exists():
                raise DocumentError(f"A document named {name} already exists. Delete it first to replace it.")
            path.write_bytes(content)
            try:
                chunks = split_document(path, f"uploads/{name}")
            except Exception as err:
                path.unlink()
                raise DocumentError("The file could not be read.") from err
            if not chunks:
                path.unlink()
                raise DocumentError("No text was found in the file. Scanned PDFs need OCR first.")
            self.sync()
        return next(d for d in self.documents() if d["source"] == f"uploads/{name}")

    def delete_upload(self, name: str) -> bool:
        """Delete a user document. Built-in documents cannot be deleted."""
        with self._lock:
            # Matching against the directory listing means a crafted name cannot leave the folder.
            match = next((p for p in self._upload_files() if p.name == name), None)
            if match is None:
                return False
            match.unlink()
            self.sync()
            return True

    def status(self) -> Dict[str, Any]:
        """Index status. Does not wait for indexing to finish."""
        return {
            "ready": self._ready,
            "chunks": len(self._chunks),
            "retrieval": "hybrid" if self._store is not None else "keyword only",
            "embedding_model": config.EMBEDDING_MODEL,
            "reranker_model": self._reranker_model if self._reranker is not None else None,
            "error": self._dense_error,
        }


_knowledge_base: Optional[KnowledgeBase] = None
_create_lock = threading.Lock()


def get_knowledge_base() -> KnowledgeBase:
    """Process-wide knowledge base."""
    global _knowledge_base
    with _create_lock:
        if _knowledge_base is None:
            _knowledge_base = KnowledgeBase()
        return _knowledge_base


def warm_up_knowledge_base() -> None:
    """Index at startup so the first question is not slow."""
    try:
        get_knowledge_base().ensure_ready()
    except Exception:
        logger.exception("Knowledge base indexing failed.")
