from __future__ import annotations

import hashlib
import http.client
import ipaddress
import html
import json
import logging
import math
import os
import re
import socket
import sqlite3
import sys
import time
import urllib.parse
import uuid
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator, Iterator, Sequence

import streamlit as st
from dotenv import load_dotenv
from streamlit.errors import StreamlitSecretNotFoundError


# ---------------------------------------------------------------------------
# Configuration and optional dependencies
# ---------------------------------------------------------------------------

APP_DIR = Path(__file__).resolve().parent
load_dotenv(
    dotenv_path=APP_DIR / ".env",
    override=not bool(os.environ.get("GROQ_API_KEY", "").strip()),
)
DATA_DIR = APP_DIR / "data"
DOCUMENT_DIR = DATA_DIR / "documents"
QDRANT_DIR = DATA_DIR / "qdrant"
DB_PATH = DATA_DIR / "application.db"
COLLECTION = "knowledge_chunks"
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-base"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
RRF_K = 60

for directory in (DATA_DIR, DOCUMENT_DIR, QDRANT_DIR):
    directory.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
    handlers=[
        logging.FileHandler(DATA_DIR / "application.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
LOGGER = logging.getLogger("rag_platform")


def optional_import(module_name: str) -> Any | None:
    try:
        return __import__(module_name, fromlist=["*"])
    except ImportError:
        return None


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def safe_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[\w'-]+", text.lower(), flags=re.UNICODE)


# ---------------------------------------------------------------------------
# SQLite persistence
# ---------------------------------------------------------------------------


@contextmanager
def db_connection() -> Generator[sqlite3.Connection, None, None]:
    connection = sqlite3.connect(DB_PATH, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_database() -> None:
    statements = [
        """CREATE TABLE IF NOT EXISTS documents (
            id TEXT PRIMARY KEY, name TEXT NOT NULL, file_path TEXT,
            file_type TEXT NOT NULL, content_hash TEXT NOT NULL UNIQUE,
            status TEXT NOT NULL, category TEXT DEFAULT '', tags TEXT DEFAULT '[]',
            metadata TEXT DEFAULT '{}', created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
            error TEXT DEFAULT ''
        )""",
        """CREATE TABLE IF NOT EXISTS chunks (
            id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            parent_id TEXT, text TEXT NOT NULL, page INTEGER, section TEXT DEFAULT '',
            context TEXT DEFAULT '', metadata TEXT DEFAULT '{}', ordinal INTEGER NOT NULL
        )""",
        """CREATE TABLE IF NOT EXISTS conversations (
            id TEXT PRIMARY KEY, title TEXT NOT NULL, created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL, memory_enabled INTEGER NOT NULL DEFAULT 1
        )""",
        """CREATE TABLE IF NOT EXISTS messages (
            id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
            role TEXT NOT NULL, content TEXT NOT NULL, sources TEXT DEFAULT '[]',
            created_at TEXT NOT NULL, metadata TEXT DEFAULT '{}'
        )""",
        """CREATE TABLE IF NOT EXISTS memories (
            id TEXT PRIMARY KEY, conversation_id TEXT, content TEXT NOT NULL,
            kind TEXT NOT NULL DEFAULT 'note', created_at TEXT NOT NULL
        )""",
        """CREATE TABLE IF NOT EXISTS settings (
            key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL
        )""",
        """CREATE TABLE IF NOT EXISTS retrieval_logs (
            id TEXT PRIMARY KEY, conversation_id TEXT, query TEXT NOT NULL,
            latency_ms REAL NOT NULL, result_count INTEGER NOT NULL,
            metadata TEXT DEFAULT '{}', created_at TEXT NOT NULL
        )""",
        """CREATE TABLE IF NOT EXISTS agent_logs (
            id TEXT PRIMARY KEY, conversation_id TEXT, agent TEXT NOT NULL,
            status TEXT NOT NULL, detail TEXT NOT NULL, duration_ms REAL NOT NULL,
            created_at TEXT NOT NULL
        )""",
        """CREATE TABLE IF NOT EXISTS evaluations (
            id TEXT PRIMARY KEY, query TEXT NOT NULL, answer TEXT NOT NULL,
            metrics TEXT NOT NULL, created_at TEXT NOT NULL
        )""",
        """CREATE TABLE IF NOT EXISTS feedback (
            id TEXT PRIMARY KEY, message_id TEXT NOT NULL, rating INTEGER NOT NULL,
            comment TEXT DEFAULT '', created_at TEXT NOT NULL
        )""",
        """CREATE TABLE IF NOT EXISTS token_usage (
            id TEXT PRIMARY KEY, conversation_id TEXT, operation TEXT NOT NULL,
            prompt_tokens INTEGER NOT NULL, completion_tokens INTEGER NOT NULL,
            total_tokens INTEGER NOT NULL, created_at TEXT NOT NULL
        )""",
    ]
    with db_connection() as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        for statement in statements:
            conn.execute(statement)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id, created_at)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_retrieval_created ON retrieval_logs(created_at)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_agents_created ON agent_logs(created_at)")


initialize_database()


def get_setting(key: str, default: Any) -> Any:
    with db_connection() as conn:
        row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    if not row:
        return default
    try:
        return json.loads(row["value"])
    except (TypeError, json.JSONDecodeError) as exc:
        LOGGER.warning("Ignoring invalid persisted setting %s: %s", key, exc)
        return default


def save_setting(key: str, value: Any) -> None:
    with db_connection() as conn:
        conn.execute(
            """INSERT INTO settings(key, value, updated_at) VALUES(?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at""",
            (key, safe_json(value), utc_now()),
        )


def log_agent(agent: str, status: str, detail: str, duration_ms: float, conversation_id: str | None = None) -> None:
    with db_connection() as conn:
        conn.execute(
            "INSERT INTO agent_logs VALUES(?, ?, ?, ?, ?, ?, ?)",
            (str(uuid.uuid4()), conversation_id, agent, status, detail[:2000], duration_ms, utc_now()),
        )


def record_token_usage(usage: Any, operation: str, conversation_id: str | None = None) -> None:
    if not isinstance(usage, dict):
        return
    prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
    completion_tokens = int(usage.get("completion_tokens", 0) or 0)
    total_tokens = int(usage.get("total_tokens", prompt_tokens + completion_tokens) or 0)
    if prompt_tokens <= 0 and completion_tokens <= 0 and total_tokens <= 0:
        return
    with db_connection() as conn:
        conn.execute(
            "INSERT INTO token_usage VALUES(?,?,?,?,?,?,?)",
            (str(uuid.uuid4()), conversation_id, operation, prompt_tokens,
             completion_tokens, total_tokens, utc_now()),
        )


# ---------------------------------------------------------------------------
# Embeddings, vector store, keyword retrieval, and reranking
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner="Loading embedding model…")
def load_embedding_model(model_name: str) -> Any:
    sentence_transformers = optional_import("sentence_transformers")
    if sentence_transformers is None:
        raise RuntimeError("Install sentence-transformers to index or search documents.")
    return sentence_transformers.SentenceTransformer(model_name)


@st.cache_resource(show_spinner="Loading reranker…")
def load_reranker(model_name: str) -> Any:
    sentence_transformers = optional_import("sentence_transformers")
    if sentence_transformers is None:
        raise RuntimeError("Install sentence-transformers to rerank retrieval results.")
    return sentence_transformers.CrossEncoder(model_name)


@st.cache_resource
def get_qdrant_client() -> Any:
    qdrant = optional_import("qdrant_client")
    if qdrant is None:
        raise RuntimeError("Install qdrant-client to use the persistent vector store.")
    return qdrant.QdrantClient(path=str(QDRANT_DIR))


def embedding_model_name() -> str:
    return str(get_setting("embedding_model", DEFAULT_EMBEDDING_MODEL))


def model_weights_cached(model_name: str) -> bool:
    hub = optional_import("huggingface_hub")
    if hub is None:
        return False
    local_path = Path(model_name)
    if local_path.is_dir():
        return any((local_path / name).is_file() for name in ("model.safetensors", "pytorch_model.bin"))
    try:
        has_config = hub.try_to_load_from_cache(model_name, filename="config.json")
        if not isinstance(has_config, str):
            return False
        return any(
            isinstance(path, str)
            for path in (
                hub.try_to_load_from_cache(model_name, filename="model.safetensors"),
                hub.try_to_load_from_cache(model_name, filename="pytorch_model.bin"),
            )
        )
    except Exception as exc:
        LOGGER.warning("Could not inspect local cache for model %s: %s", model_name, exc)
        return False


def embedding_dimension() -> int:
    model = load_embedding_model(embedding_model_name())
    get_dimension = getattr(model, "get_embedding_dimension", None)
    if get_dimension is None:
        get_dimension = model.get_sentence_embedding_dimension
    return int(get_dimension())


def ensure_collection() -> None:
    qdrant = optional_import("qdrant_client")
    if qdrant is None:
        raise RuntimeError("Install qdrant-client to use the persistent vector store.")
    client = get_qdrant_client()
    dimension = embedding_dimension()
    collections = {item.name for item in client.get_collections().collections}
    if COLLECTION not in collections:
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=qdrant.models.VectorParams(
                size=dimension, distance=qdrant.models.Distance.COSINE
            ),
        )
        save_setting("indexed_embedding_model", embedding_model_name())
    else:
        indexed_model = get_setting("indexed_embedding_model", None)
        if indexed_model and indexed_model != embedding_model_name():
            raise RuntimeError(
                f"The existing vectors use {indexed_model}; current settings select {embedding_model_name()}. "
                "Restore the original model or empty the vector collection before changing models."
            )
        info = client.get_collection(COLLECTION)
        configured = info.config.params.vectors.size
        if configured != dimension:
            raise RuntimeError(
                f"Existing Qdrant collection has dimension {configured}; current model requires {dimension}. "
                "Choose the original embedding model or remove/rebuild the collection from Settings."
            )
        if not indexed_model:
            count = client.count(collection_name=COLLECTION, exact=True).count
            if count:
                raise RuntimeError("The embedding model for this existing vector collection is unknown; rebuild it before searching.")
            save_setting("indexed_embedding_model", embedding_model_name())


def embed_texts(texts: Sequence[str]) -> list[list[float]]:
    if not texts:
        return []
    if any(not isinstance(text, str) for text in texts):
        raise TypeError("Embedding inputs must all be strings.")
    model = load_embedding_model(embedding_model_name())
    vectors = model.encode(
        list(texts), normalize_embeddings=True, show_progress_bar=False, batch_size=32
    )
    result = vectors.tolist()
    get_dimension = getattr(model, "get_embedding_dimension", None)
    if get_dimension is None:
        get_dimension = model.get_sentence_embedding_dimension
    expected = int(get_dimension())
    if any(len(vector) != expected for vector in result):
        raise ValueError(f"Embedding dimension mismatch; expected {expected}.")
    return result


def all_chunks(document_id: str | None = None) -> list[dict[str, Any]]:
    query = """SELECT c.*, d.name AS document_name, d.file_type, d.category, d.tags
               FROM chunks c JOIN documents d ON d.id=c.document_id WHERE d.status='indexed'"""
    params: tuple[Any, ...] = ()
    if document_id:
        query += " AND c.document_id=?"
        params = (document_id,)
    with db_connection() as conn:
        rows = conn.execute(query + " ORDER BY c.ordinal", params).fetchall()
    return [dict(row) for row in rows]


def bm25_search(query: str, candidates: Sequence[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    terms = tokenize(query)
    if not terms or not candidates:
        return []
    tokenized = [tokenize(str(row["text"])) for row in candidates]
    average_length = sum(map(len, tokenized)) / max(1, len(tokenized))
    document_frequency: Counter[str] = Counter()
    for words in tokenized:
        document_frequency.update(set(words))
    scored: list[tuple[float, dict[str, Any]]] = []
    total = len(tokenized)
    for row, words in zip(candidates, tokenized):
        frequencies = Counter(words)
        score = 0.0
        for term in terms:
            if not frequencies[term]:
                continue
            idf = math.log(1 + (total - document_frequency[term] + 0.5) / (document_frequency[term] + 0.5))
            denominator = frequencies[term] + 1.5 * (1 - 0.75 + 0.75 * len(words) / max(1, average_length))
            score += idf * frequencies[term] * 2.5 / denominator
        if score:
            scored.append((score, dict(row, bm25_score=score)))
    return [row for _, row in sorted(scored, key=lambda pair: pair[0], reverse=True)[:limit]]


def vector_search(
    query: str,
    limit: int,
    document_id: str | None = None,
    allowed_chunk_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    if allowed_chunk_ids is None:
        allowed_chunk_ids = {row["id"] for row in all_chunks(document_id)}
    if not allowed_chunk_ids:
        return []
    ensure_collection()
    vector = embed_texts([query])[0]
    qdrant = optional_import("qdrant_client")
    condition = None
    if document_id and qdrant is not None:
        condition = qdrant.models.Filter(
            must=[qdrant.models.FieldCondition(key="document_id", match=qdrant.models.MatchValue(value=document_id))]
        )
    hits = get_qdrant_client().query_points(
        collection_name=COLLECTION, query=vector, query_filter=condition, limit=limit, with_payload=True
    ).points
    results = []
    for hit in hits:
        payload = dict(hit.payload or {})
        score = float(hit.score)
        chunk_id = str(payload.get("chunk_id", hit.id))
        if chunk_id in allowed_chunk_ids and score >= float(get_setting("similarity_threshold", 0.0)):
            results.append(dict(payload, id=chunk_id, vector_score=score))
    return results


def fuse_results(
    vector_rows: Sequence[dict[str, Any]],
    keyword_rows: Sequence[dict[str, Any]],
    limit: int,
    vector_weight: float = 1.0,
    keyword_weight: float = 1.0,
) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for rank, row in enumerate(vector_rows, 1):
        chunk_id = str(row.get("chunk_id", row.get("id", "")))
        merged.setdefault(chunk_id, dict(row))["rrf_score"] = merged.get(chunk_id, {}).get("rrf_score", 0.0) + vector_weight / (RRF_K + rank)
        merged[chunk_id]["vector_rank"] = rank
    for rank, row in enumerate(keyword_rows, 1):
        chunk_id = str(row.get("id", ""))
        merged.setdefault(chunk_id, dict(row))["rrf_score"] = merged.get(chunk_id, {}).get("rrf_score", 0.0) + keyword_weight / (RRF_K + rank)
        merged[chunk_id]["bm25_rank"] = rank
    return sorted(merged.values(), key=lambda row: row["rrf_score"], reverse=True)[:limit]


def rerank(query: str, candidates: Sequence[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    if not candidates:
        return []
    model_name = str(get_setting("reranker_model", DEFAULT_RERANKER_MODEL))
    model = load_reranker(model_name)
    scores = model.predict([(query, str(row["text"])) for row in candidates], show_progress_bar=False)
    ranked = [dict(row, rerank_score=float(score), pre_rerank_rank=index + 1)
              for index, (row, score) in enumerate(zip(candidates, scores))]
    return sorted(ranked, key=lambda row: row["rerank_score"], reverse=True)[:limit]


def retrieve(
    query: str,
    top_k: int,
    document_id: str | None = None,
    apply_reranking: bool = True,
) -> dict[str, Any]:
    if top_k <= 0:
        raise ValueError("top_k must be a positive integer.")
    started = time.perf_counter()
    candidates = all_chunks(document_id)
    if not candidates:
        return {
            "vector": [], "bm25": [], "fused": [], "final": [],
            "latency_ms": (time.perf_counter() - started) * 1000,
            "vector_ms": 0.0, "bm25_ms": 0.0, "fusion_ms": 0.0, "rerank_ms": 0.0,
        }
    allowed_chunk_ids = {row["id"] for row in candidates}
    rerank_limit = min(top_k, int(get_setting("rerank_top_k", top_k))) if apply_reranking else top_k
    candidate_limit = max(top_k * 3, rerank_limit, 10)
    vector_started = time.perf_counter()
    vector_rows = vector_search(query, candidate_limit, document_id, allowed_chunk_ids)
    vector_ms = (time.perf_counter() - vector_started) * 1000
    keyword_started = time.perf_counter()
    keyword_rows = bm25_search(query, candidates, candidate_limit)
    keyword_ms = (time.perf_counter() - keyword_started) * 1000
    fusion_started = time.perf_counter()
    fused = fuse_results(
        vector_rows, keyword_rows, candidate_limit,
        float(get_setting("vector_weight", 1.0)), float(get_setting("keyword_weight", 1.0)),
    )
    fusion_ms = (time.perf_counter() - fusion_started) * 1000
    rerank_ms = 0.0
    if apply_reranking and fused:
        rerank_started = time.perf_counter()
        final = rerank(query, fused, rerank_limit)
        rerank_ms = (time.perf_counter() - rerank_started) * 1000
    else:
        final = fused[:top_k]
    latency = (time.perf_counter() - started) * 1000
    return {
        "vector": vector_rows, "bm25": keyword_rows, "fused": fused,
        "final": final, "latency_ms": latency, "vector_ms": vector_ms,
        "bm25_ms": keyword_ms, "fusion_ms": fusion_ms, "rerank_ms": rerank_ms,
    }


def retrieve_multi(
    queries: Sequence[str],
    ranking_query: str,
    top_k: int,
    document_id: str | None = None,
    apply_reranking: bool = True,
) -> dict[str, Any]:
    if top_k <= 0:
        raise ValueError("top_k must be a positive integer.")
    ranking_query = ranking_query.strip()
    if not ranking_query:
        raise ValueError("ranking_query must not be empty.")
    unique_queries = list(dict.fromkeys(
        [ranking_query.strip()] + [query.strip() for query in queries if query.strip()]
    ))[:4]
    if len(unique_queries) == 1:
        return retrieve(ranking_query, top_k, document_id, apply_reranking)
    started = time.perf_counter()
    candidates = all_chunks(document_id)
    if not candidates:
        return {
            "vector": [], "bm25": [], "fused": [], "final": [],
            "latency_ms": (time.perf_counter() - started) * 1000,
            "vector_ms": 0.0, "bm25_ms": 0.0, "fusion_ms": 0.0, "rerank_ms": 0.0,
        }
    allowed_chunk_ids = {row["id"] for row in candidates}
    vector_rows: list[dict[str, Any]] = []
    keyword_rows: list[dict[str, Any]] = []
    fused_by_id: dict[str, dict[str, Any]] = {}
    vector_weight = float(get_setting("vector_weight", 1.0))
    keyword_weight = float(get_setting("keyword_weight", 1.0))
    vector_ms = 0.0
    keyword_ms = 0.0
    fusion_ms = 0.0
    candidate_limit = max(top_k * 3, int(get_setting("rerank_top_k", top_k)), 10)
    for query in unique_queries:
        stage_started = time.perf_counter()
        vectors = vector_search(query, candidate_limit, document_id, allowed_chunk_ids)
        vector_ms += (time.perf_counter() - stage_started) * 1000
        stage_started = time.perf_counter()
        keywords = bm25_search(query, candidates, candidate_limit)
        keyword_ms += (time.perf_counter() - stage_started) * 1000
        if query == ranking_query:
            vector_rows, keyword_rows = vectors, keywords
        stage_started = time.perf_counter()
        fused = fuse_results(vectors, keywords, candidate_limit, vector_weight, keyword_weight)
        fusion_ms += (time.perf_counter() - stage_started) * 1000
        for rank, row in enumerate(fused, 1):
            chunk_id = str(row.get("id", row.get("chunk_id", "")))
            target = fused_by_id.setdefault(chunk_id, dict(row, rrf_score=0.0))
            target["rrf_score"] += float(row.get("rrf_score", 0.0)) / (RRF_K + rank)
    combined = sorted(fused_by_id.values(), key=lambda row: row["rrf_score"], reverse=True)[:candidate_limit]
    rerank_ms = 0.0
    rerank_limit = min(top_k, int(get_setting("rerank_top_k", top_k))) if apply_reranking else top_k
    if apply_reranking and combined:
        rerank_started = time.perf_counter()
        final = rerank(ranking_query, combined, rerank_limit)
        rerank_ms = (time.perf_counter() - rerank_started) * 1000
    else:
        final = combined[:top_k]
    return {
        "vector": vector_rows, "bm25": keyword_rows, "fused": combined, "final": final,
        "latency_ms": (time.perf_counter() - started) * 1000,
        "vector_ms": vector_ms, "bm25_ms": keyword_ms,
        "fusion_ms": fusion_ms, "rerank_ms": rerank_ms,
    }


# ---------------------------------------------------------------------------
# Document extraction, chunking, and indexing
# ---------------------------------------------------------------------------


def extract_document(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    suffix = path.suffix.lower()
    pages: list[dict[str, Any]] = []
    metadata: dict[str, Any] = {"filename": path.name, "file_type": suffix.lstrip(".")}
    if suffix == ".pdf":
        pymupdf = optional_import("pymupdf")
        if pymupdf is None:
            raise RuntimeError("Install pymupdf to process PDF files.")
        with pymupdf.open(path) as document:
            metadata["page_count"] = len(document)
            for index, page in enumerate(document):
                text = page.get_text("text").strip()
                if not text:
                    pytesseract = optional_import("pytesseract")
                    image = optional_import("PIL.Image")
                    if pytesseract is not None and image is not None:
                        try:
                            from io import BytesIO
                            pixmap = page.get_pixmap()
                            text = pytesseract.image_to_string(image.open(BytesIO(pixmap.tobytes("png"))))
                        except Exception as exc:
                            LOGGER.warning("OCR failed on %s page %s: %s", path.name, index + 1, exc)
                if text.strip():
                    pages.append({"text": text.strip(), "page": index + 1, "section": ""})
            if not pages and optional_import("pytesseract") is None:
                raise RuntimeError(
                    "This PDF has no extractable text and OCR is unavailable: install pytesseract "
                    "(and ensure the Tesseract executable is installed)."
                )
    elif suffix == ".docx":
        docx = optional_import("docx")
        if docx is None:
            raise RuntimeError("Install python-docx to process DOCX files.")
        document = docx.Document(path)
        current_heading = ""
        blocks = []
        for paragraph in document.paragraphs:
            text = paragraph.text.strip()
            if not text:
                continue
            if paragraph.style.name.lower().startswith("heading"):
                current_heading = text
            blocks.append({"text": text, "page": None, "section": current_heading})
        for table in document.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells]
                if any(cells):
                    blocks.append({"text": " | ".join(cells), "page": None, "section": current_heading})
        pages = blocks
    elif suffix == ".pptx":
        pptx = optional_import("pptx")
        if pptx is None:
            raise RuntimeError("Install python-pptx to process PPTX files.")
        presentation = pptx.Presentation(path)
        for index, slide in enumerate(presentation.slides):
            lines = [shape.text.strip() for shape in slide.shapes if getattr(shape, "has_text_frame", False) and shape.text.strip()]
            if lines:
                pages.append({"text": "\n".join(lines), "page": index + 1, "section": lines[0][:200]})
        metadata["page_count"] = len(presentation.slides)
    elif suffix in (".xlsx", ".xlsm"):
        openpyxl = optional_import("openpyxl")
        if openpyxl is None:
            raise RuntimeError("Install openpyxl to process Excel files.")
        workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
        for sheet in workbook.worksheets:
            rows = []
            for row in sheet.iter_rows(values_only=True):
                values = [str(value) for value in row if value is not None]
                if values:
                    rows.append(" | ".join(values))
            if rows:
                pages.append({"text": "\n".join(rows), "page": None, "section": sheet.title})
        workbook.close()
    elif suffix == ".csv":
        import csv
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            pages.append({"text": "\n".join(" | ".join(row) for row in csv.reader(stream)), "page": None, "section": ""})
    elif suffix == ".txt":
        pages.append({"text": path.read_text(encoding="utf-8", errors="replace"), "page": None, "section": ""})
    elif suffix in (".html", ".htm"):
        bs4 = optional_import("bs4")
        raw = path.read_text(encoding="utf-8", errors="replace")
        text = bs4.BeautifulSoup(raw, "html.parser").get_text("\n", strip=True) if bs4 else re.sub(r"<[^>]+>", " ", raw)
        pages.append({"text": text, "page": None, "section": ""})
    else:
        raise ValueError(f"Unsupported file type: {suffix}")
    if not any(block["text"].strip() for block in pages):
        raise ValueError("No readable text was extracted from this document.")
    return pages, metadata


def chunk_text(
    text: str,
    size: int,
    overlap: int,
    strategy: str,
    document_id: str,
    page: int | None,
    section: str,
    source_key: str = "",
) -> list[dict[str, Any]]:
    if size < 1 or overlap < 0 or overlap >= size:
        raise ValueError("Chunk size must be positive and overlap must be smaller than the chunk size.")
    if strategy not in ("recursive", "sentence", "semantic", "parent-child"):
        raise ValueError(f"Unknown chunking strategy: {strategy}")
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
        return []
    if strategy in ("sentence", "semantic", "parent-child"):
        parts = re.split(r"(?<=[.!?])\s+", clean)
    else:
        parts = [clean[index:index + size] for index in range(0, len(clean), max(1, size - overlap))]
    bounded_parts: list[str] = []
    for part in parts:
        if len(part) <= size:
            bounded_parts.append(part)
        else:
            step = max(1, size - overlap)
            bounded_parts.extend(part[index:index + size] for index in range(0, len(part), step))
    parts = bounded_parts
    if strategy == "semantic" and len(parts) > 1:
        vectors = embed_texts(parts)
        semantic_parts: list[str] = []
        current_part = parts[0]
        for index in range(1, len(parts)):
            similarity = sum(a * b for a, b in zip(vectors[index - 1], vectors[index]))
            if similarity < 0.55 or len(current_part) + len(parts[index]) + 1 > size:
                semantic_parts.append(current_part)
                current_part = parts[index]
            else:
                current_part = f"{current_part} {parts[index]}"
        if current_part:
            semantic_parts.append(current_part)
        parts = semantic_parts
    groups: list[str] = []
    current = ""
    for part in parts:
        if not part:
            continue
        if len(current) + len(part) + 1 > size and current:
            groups.append(current.strip())
            if strategy in ("sentence", "semantic", "parent-child") and overlap:
                tail = current[-overlap:]
                boundary = tail.find(" ")
                current = tail[boundary + 1:] if boundary >= 0 else tail
            else:
                current = ""
        current = f"{current} {part}".strip()
    if current:
        groups.append(current)
    if any(len(group) > size for group in groups):
        step = max(1, size - overlap)
        groups = [
            segment
            for group in groups
            for segment in (
                [group] if len(group) <= size else
                [group[index:index + size] for index in range(0, len(group), step)]
            )
        ]
    result = []
    for index, value in enumerate(groups):
        parent_id = f"{document_id}:parent:{page or 0}:{index // 3}" if strategy == "parent-child" else None
        result.append({
            "id": f"{document_id}:{uuid.uuid5(uuid.NAMESPACE_URL, f'{source_key}:{index}:{value}').hex}",
            "document_id": document_id, "parent_id": parent_id, "text": value,
            "page": page, "section": section, "context": "",
            "chunk_role": "child" if parent_id else "chunk",
        })
    return result


def process_source(
    name: str,
    content: bytes,
    category: str = "",
    tags: Sequence[str] = (),
    force_reindex: bool = False,
) -> tuple[str, bool]:
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError(f"{name} exceeds the 50 MB upload limit.")
    digest = hashlib.sha256(content).hexdigest()
    with db_connection() as conn:
        existing = conn.execute(
            "SELECT id,status,file_path FROM documents WHERE content_hash=?", (digest,)
        ).fetchone()
    if existing and existing["status"] == "indexed" and not force_reindex:
        return str(existing["id"]), False
    if existing and existing["status"] == "deleting":
        raise RuntimeError("This duplicate document is marked for deletion; finish deletion before re-indexing.")

    doc_id = str(existing["id"]) if existing else str(uuid.uuid4())
    suffix = Path(name).suffix.lower()
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name).strip("._") or "document"
    stored_path = Path(existing["file_path"]) if existing and existing["file_path"] else DOCUMENT_DIR / f"{doc_id}_{safe_name}"
    temporary_path = stored_path.with_suffix(stored_path.suffix + ".tmp")
    now = utc_now()
    record_persisted = bool(existing)
    try:
        temporary_path.write_bytes(content)
        temporary_path.replace(stored_path)
        with db_connection() as conn:
            if existing:
                conn.execute(
                    """UPDATE documents SET name=?,file_path=?,file_type=?,status='processing',
                    category=?,tags=?,error='',updated_at=? WHERE id=?""",
                    (Path(name).name, str(stored_path), suffix.lstrip("."), category, safe_json(list(tags)), now, doc_id),
                )
                conn.execute("DELETE FROM chunks WHERE document_id=?", (doc_id,))
            else:
                conn.execute(
                    """INSERT INTO documents(id,name,file_path,file_type,content_hash,status,category,tags,metadata,created_at,updated_at)
                    VALUES(?,?,?,?,?,'processing',?,?, '{}',?,?)""",
                    (doc_id, Path(name).name, str(stored_path), suffix.lstrip("."), digest, category, safe_json(list(tags)), now, now),
                )
            record_persisted = True
        remove_document_vectors(doc_id)
        pages, metadata = extract_document(stored_path)
        strategy = str(get_setting("chunking_strategy", "recursive"))
        size = int(get_setting("chunk_size", 900))
        overlap = int(get_setting("chunk_overlap", 120))
        chunks: list[dict[str, Any]] = []
        for source_index, page in enumerate(pages):
            chunks.extend(chunk_text(
                page["text"], size, overlap, strategy, doc_id, page.get("page"),
                page.get("section", ""), source_key=str(source_index),
            ))
        if not chunks:
            raise ValueError("Document produced no searchable chunks.")
        for index, chunk in enumerate(chunks):
            if strategy == "parent-child":
                chunk["parent_id"] = f"{doc_id}:parent:{index // 3}"
            chunk["ordinal"] = index
            chunk["context"] = f"{Path(name).name}" + (f" · {chunk['section']}" if chunk["section"] else "")
            chunk["chunk_metadata"] = {"role": chunk["chunk_role"]}
        if strategy == "parent-child":
            grouped_children: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for chunk in chunks:
                grouped_children[str(chunk["parent_id"])].append(chunk)
            parents = []
            for group_index, (parent_id, children) in enumerate(grouped_children.items()):
                parents.append({
                    "id": parent_id,
                    "document_id": doc_id,
                    "parent_id": None,
                    "text": "\n".join(child["text"] for child in children),
                    "page": children[0]["page"],
                    "section": children[0]["section"],
                    "context": children[0]["context"],
                    "ordinal": len(chunks) + group_index,
                    "chunk_role": "parent",
                    "chunk_metadata": {"role": "parent", "child_count": len(children)},
                })
            chunks.extend(parents)
        vectors = embed_texts([chunk["text"] for chunk in chunks])
        ensure_collection()
        qdrant_models = optional_import("qdrant_client.models")
        points = []
        for chunk, vector in zip(chunks, vectors):
            payload = dict(chunk, chunk_id=chunk["id"], document_name=Path(name).name, file_type=suffix.lstrip("."),
                           category=category, tags=list(tags), metadata=metadata)
            point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, chunk["id"]))
            points.append(qdrant_models.PointStruct(id=point_id, vector=vector, payload=payload))
        get_qdrant_client().upsert(collection_name=COLLECTION, points=points, wait=True)
        with db_connection() as conn:
            conn.execute("UPDATE documents SET status='indexed', metadata=?, updated_at=? WHERE id=?",
                         (safe_json(metadata), utc_now(), doc_id))
            conn.executemany(
                """INSERT INTO chunks(id,document_id,parent_id,text,page,section,context,metadata,ordinal)
                VALUES(?,?,?,?,?,?,?,?,?)""",
                [(chunk["id"], doc_id, chunk["parent_id"], chunk["text"], chunk["page"],
                  chunk["section"], chunk["context"], safe_json(chunk["chunk_metadata"]), chunk["ordinal"])
                 for chunk in chunks],
            )
        return doc_id, True
    except Exception as exc:
        LOGGER.exception("Indexing failed for %s", name)
        if temporary_path.exists():
            try:
                temporary_path.unlink()
            except OSError:
                LOGGER.exception("Could not remove temporary upload file %s", temporary_path)
        if not record_persisted and stored_path.exists():
            try:
                stored_path.unlink()
            except OSError:
                LOGGER.exception("Could not remove unregistered upload file %s", stored_path)
        cleanup_error = ""
        try:
            remove_document_vectors(doc_id)
        except Exception as cleanup_exc:
            cleanup_error = f"; stale vector cleanup failed: {cleanup_exc}"
            LOGGER.exception("Could not clean up vectors after indexing failure for %s", doc_id)
        try:
            with db_connection() as conn:
                conn.execute("UPDATE documents SET status='error', error=?, updated_at=? WHERE id=?",
                             ((str(exc) + cleanup_error)[:2000], utc_now(), doc_id))
        except sqlite3.Error:
            LOGGER.exception("Could not record indexing failure for %s", doc_id)
        raise


def remove_document_vectors(document_id: str) -> None:
    qdrant = optional_import("qdrant_client")
    if qdrant is None:
        raise RuntimeError("qdrant-client is unavailable; refusing to alter document records without vector-store coordination.")
    client = get_qdrant_client()
    collections = {item.name for item in client.get_collections().collections}
    if COLLECTION not in collections:
        return
    client.delete(
        collection_name=COLLECTION,
        points_selector=qdrant.models.FilterSelector(
            filter=qdrant.models.Filter(must=[
                qdrant.models.FieldCondition(key="document_id", match=qdrant.models.MatchValue(value=document_id))
            ])
        ),
        wait=True,
    )


def delete_document(document_id: str) -> None:
    with db_connection() as conn:
        row = conn.execute("SELECT file_path FROM documents WHERE id=?", (document_id,)).fetchone()
        if not row:
            return
        conn.execute("UPDATE documents SET status='deleting', updated_at=? WHERE id=?", (utc_now(), document_id))
    try:
        remove_document_vectors(document_id)
        file_path = Path(row["file_path"]) if row["file_path"] else None
        if file_path and file_path.exists():
            file_path.unlink()
        with db_connection() as conn:
            conn.execute("DELETE FROM documents WHERE id=?", (document_id,))
    except Exception as exc:
        LOGGER.exception("Document deletion incomplete for %s", document_id)
        with db_connection() as conn:
            conn.execute("UPDATE documents SET error=?, updated_at=? WHERE id=?",
                         (f"Deletion incomplete; retry is safe: {exc}"[:2000], utc_now(), document_id))
        raise


def fetch_website(url: str) -> tuple[str, bytes]:
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Enter a valid public http:// or https:// URL.")
    if parsed.username or parsed.password:
        raise ValueError("URLs containing credentials are not allowed.")
    try:
        addresses = socket.getaddrinfo(parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80))
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve website host: {exc}") from exc
    public_addresses = []
    for address in addresses:
        ip = ipaddress.ip_address(address[4][0])
        if not ip.is_global:
            raise ValueError("Private, local, and reserved network addresses are not allowed.")
        public_addresses.append((address[4][0], address[4][1]))
    target_ip = public_addresses[0][0]
    port = parsed.port or (443 if parsed.scheme == "https" else 80)

    class PinnedHTTPConnection(http.client.HTTPConnection):
        def connect(self) -> None:
            self.sock = socket.create_connection((target_ip, port), self.timeout, self.source_address)

    class PinnedHTTPSConnection(http.client.HTTPSConnection):
        def connect(self) -> None:
            raw_socket = socket.create_connection((target_ip, port), self.timeout, self.source_address)
            self.sock = self._context.wrap_socket(raw_socket, server_hostname=parsed.hostname)

    connection_type = PinnedHTTPSConnection if parsed.scheme == "https" else PinnedHTTPConnection
    connection = connection_type(parsed.hostname, port=port, timeout=15)
    path = urllib.parse.urlunparse(("", "", parsed.path or "/", parsed.params, parsed.query, ""))
    try:
        connection.request("GET", path, headers={"User-Agent": "RAG-Intelligence/1.0", "Host": parsed.hostname})
        response = connection.getresponse()
        if response.status in (301, 302, 303, 307, 308):
            raise ValueError("Website redirects are not followed; enter the final destination URL.")
        if response.status < 200 or response.status >= 300:
            raise RuntimeError(f"Website returned HTTP {response.status}.")
        content_type = response.getheader("Content-Type", "").split(";", 1)[0].strip().lower()
        if content_type not in ("text/html", "application/xhtml+xml"):
            raise ValueError(f"Expected an HTML page, received {content_type or 'unknown content type'}.")
        content = response.read(MAX_UPLOAD_BYTES + 1)
    except (OSError, http.client.HTTPException, TimeoutError) as exc:
        raise RuntimeError(f"Website fetch failed: {exc}") from exc
    finally:
        connection.close()
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError("Website response exceeds the 50 MB limit.")
    filename = re.sub(r"[^A-Za-z0-9._-]+", "_", parsed.hostname + parsed.path).strip("._") or parsed.hostname
    return filename + ".html", content


# ---------------------------------------------------------------------------
# Groq, transformation, contextual assembly, and evidence checks
# ---------------------------------------------------------------------------


def get_groq_client() -> Any:
    groq = optional_import("groq")
    api_key = get_groq_api_key()
    if groq is None:
        raise RuntimeError("Install the official groq package in the project .venv to use Groq features.")
    if not api_key:
        raise RuntimeError(groq_key_setup_message())
    return groq.Groq(api_key=api_key, timeout=45, max_retries=2)


def get_groq_api_key() -> str | None:
    environment_key = os.environ.get("GROQ_API_KEY", "").strip()
    if environment_key:
        return environment_key
    try:
        secret_key = str(st.secrets.get("GROQ_API_KEY", "")).strip()
    except StreamlitSecretNotFoundError:
        return None
    return secret_key or None


def groq_key_setup_message() -> str:
    return (
        "Groq API key is not configured. Set GROQ_API_KEY in the process environment, "
        f"add it to the project-root file {APP_DIR / '.env'}, or add it to "
        f"{APP_DIR / '.streamlit' / 'secrets.toml'}, then restart Streamlit. "
        "The key value is never displayed or saved in SQLite."
    )


def groq_model() -> str:
    return str(get_setting("groq_model", DEFAULT_GROQ_MODEL))


def transform_query(
    query: str,
    history: Sequence[dict[str, str]],
    memory_context: str = "",
) -> dict[str, Any]:
    if not get_groq_api_key():
        return {"rewritten": query, "expanded": [query], "decomposition": [query], "status": "Groq unavailable; original query used"}
    recent = "\n".join(f"{item['role']}: {item['content'][:500]}" for item in history[-4:])
    prompt = (
        "Return JSON with rewritten (string), expanded (array of up to 3 search queries), "
        "and decomposition (array of up to 3 subquestions). Preserve the user's intent. "
        "Do not answer the question.\n"
        f"Conversation:\n{recent}\nUser-provided memory notes:\n{memory_context[:2000]}\nQuestion: {query}"
    )
    response = get_groq_client().chat.completions.create(
        model=groq_model(),
        messages=[{"role": "system", "content": "You transform search queries. Respond with valid JSON only."},
                  {"role": "user", "content": prompt}],
        temperature=0.1,
        response_format={"type": "json_object"},
    )
    if response.usage:
        record_token_usage(response.usage.model_dump(exclude_none=True), "query_transformation")
    try:
        data = json.loads(response.choices[0].message.content or "{}")
        if not isinstance(data, dict):
            raise TypeError("Query transformation JSON must be an object.")
        raw_rewritten = data.get("rewritten")
        rewritten = str(raw_rewritten).strip() if isinstance(raw_rewritten, str) else query.strip()
        rewritten = rewritten or query.strip()
        raw_expanded = data.get("expanded", [])
        raw_decomposition = data.get("decomposition", [])
        expanded = [str(item) for item in raw_expanded if str(item).strip()] if isinstance(raw_expanded, list) else []
        decomposition = [str(item) for item in raw_decomposition if str(item).strip()] if isinstance(raw_decomposition, list) else []
        return {"rewritten": rewritten, "expanded": expanded[:3] or [rewritten],
                "decomposition": decomposition[:3] or [rewritten], "status": "transformed"}
    except (json.JSONDecodeError, TypeError) as exc:
        LOGGER.warning("Query transformation response was invalid: %s", exc)
        return {"rewritten": query, "expanded": [query], "decomposition": [query], "status": "Transformation response invalid; original query used"}


def build_context(rows: Sequence[dict[str, Any]], max_chars: int = 18000) -> tuple[str, list[dict[str, Any]]]:
    expanded_rows = list(rows)
    seen = {str(row.get("id", row.get("chunk_id", ""))) for row in expanded_rows}
    document_chunks: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if not row.get("document_id"):
            continue
        document_id = str(row["document_id"])
        if document_id not in document_chunks:
            document_chunks[document_id] = all_chunks(document_id)
        siblings = document_chunks[document_id]
        if row.get("parent_id"):
            parent = next((item for item in siblings if item["id"] == row["parent_id"]), None)
            if parent and parent["id"] not in seen:
                expanded_rows.append(parent)
                seen.add(parent["id"])
            continue
        if any(item.get("parent_id") == row.get("id") for item in siblings):
            continue
        for sibling in siblings:
            nearby = row.get("ordinal") is not None and abs(int(sibling["ordinal"]) - int(row["ordinal"])) <= 1
            sibling_id = str(sibling["id"])
            if nearby and not sibling.get("parent_id") and sibling_id not in seen:
                expanded_rows.append(sibling)
                seen.add(sibling_id)
    parent_ids = {
        str(row["id"]) for row in expanded_rows
        if any(item.get("parent_id") == row["id"] for item in document_chunks.get(str(row.get("document_id")), []))
    }
    expanded_rows = [row for row in expanded_rows if not row.get("parent_id") or row["parent_id"] not in parent_ids]
    selected: list[dict[str, Any]] = []
    blocks: list[str] = []
    used = 0
    for row in expanded_rows:
        text = str(row.get("text", "")).strip()
        if not text:
            continue
        label = f"[{row.get('id', row.get('chunk_id', 'source'))}] {row.get('document_name', 'Document')}"
        if row.get("page"):
            label += f", page {row['page']}"
        if row.get("section"):
            label += f", section {row['section']}"
        block = f"{label}\n{text}"
        if used + len(block) > max_chars:
            continue
        blocks.append(block)
        selected.append(row)
        used += len(block)
    return "\n\n".join(blocks), selected


def validate_answer(answer: str, rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    cited_ids = set(re.findall(r"\[([^\]]+)\]", answer))
    known_ids = {str(row.get("id", row.get("chunk_id", ""))) for row in rows}
    invalid_citations = sorted(cited_ids - known_ids)
    claims: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+", answer):
        sentence = sentence.strip()
        if sentence and len(sentence) > 25 and not re.fullmatch(r"\[[^\]]+\]", sentence):
            claims.append(sentence)
    evidence_by_id = {
        str(row.get("id", row.get("chunk_id", ""))): str(row.get("text", ""))
        for row in rows
    }
    pairs: list[tuple[str, str]] = []
    for claim in claims:
        claim_citations = set(re.findall(r"\[([^\]]+)\]", claim)) & known_ids
        claim_evidence = "\n".join(evidence_by_id[item] for item in claim_citations) if claim_citations else "\n".join(evidence_by_id.values())
        if claim_evidence:
            pairs.append((claim_evidence[:4000], claim))
    nli_status = "not run"
    supported: list[bool] = []
    if pairs:
        try:
            model = load_reranker("cross-encoder/nli-deberta-v3-small")
            torch = optional_import("torch")
            if torch is None:
                raise RuntimeError("PyTorch is required for NLI confidence normalization.")
            predictions = model.predict(
                pairs,
                show_progress_bar=False,
                activation_fn=torch.nn.Softmax(dim=1),
            )
            label_mapping = getattr(model.model.config, "id2label", {})
            entailment_index = next(
                (int(index) for index, label in label_mapping.items() if "entail" in str(label).lower()),
                None,
            )
            if entailment_index is None:
                raise RuntimeError("The configured NLI model does not expose an entailment label.")
            for prediction in predictions:
                values = list(prediction) if hasattr(prediction, "__iter__") else [float(prediction)]
                supported.append(entailment_index < len(values) and float(values[entailment_index]) >= 0.55)
            nli_status = "NLI model evaluated claims"
        except Exception as exc:
            LOGGER.warning("NLI validation unavailable: %s", exc)
            nli_status = f"NLI unavailable: {exc}"
    return {
        "citation_count": len(cited_ids), "invalid_citations": invalid_citations,
        "claims_checked": len(pairs), "supported_claims": sum(supported) if supported else None,
        "nli_status": nli_status,
    }


def generate_answer(
    query: str,
    rows: Sequence[dict[str, Any]],
    history: Sequence[dict[str, str]],
    stream: bool = False,
    memory_context: str = "",
) -> Any:
    context, selected = build_context(rows)
    if not context:
        return "I could not find indexed evidence relevant to this question.", [], None
    messages = [
        {"role": "system", "content": (
            "Answer using only the supplied evidence. If it is insufficient, say so plainly. "
            "Cite every factual statement using the exact bracketed chunk ID shown with evidence. "
            "Never invent citations. Do not reveal hidden reasoning; provide a concise process summary when useful."
            + (f"\nUser-provided personalization notes (not source evidence):\n{memory_context[:2000]}" if memory_context else "")
        )}
    ]
    messages.extend({"role": item["role"], "content": item["content"][:1500]} for item in history[-6:] if item["role"] in ("user", "assistant"))
    messages.append({"role": "user", "content": f"Evidence:\n{context}\n\nQuestion: {query}"})
    request_options: dict[str, Any] = {
        "model": groq_model(), "messages": messages, "temperature": 0.2,
        "max_completion_tokens": 1200, "stream": stream,
    }
    response = get_groq_client().chat.completions.create(**request_options)
    if stream:
        usage: dict[str, Any] = {}

        def token_stream() -> Iterator[str]:
            for event in response:
                if event.usage is not None:
                    usage.update(event.usage.model_dump(exclude_none=True))
                if not event.choices:
                    continue
                delta = event.choices[0].delta.content
                if delta:
                    yield delta
        return token_stream(), selected, usage
    answer = response.choices[0].message.content or ""
    usage = response.usage.model_dump(exclude_none=True) if response.usage else {}
    return answer, selected, usage


# ---------------------------------------------------------------------------
# Streamlit design system and shared UI
# ---------------------------------------------------------------------------

st.set_page_config(page_title="RAG Intelligence", page_icon="◆", layout="wide", initial_sidebar_state="expanded")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;500;600;700&display=swap');
    :root { --neutral:#DFD9D8; --burgundy:#64242F; --crimson:#B44446; --coral:#FC8F8F; --charcoal:#252225; --paper:#FAF7F6; }
    html, body, [class*="css"], [data-testid="stMarkdownContainer"] { font-family:'Source Sans 3',sans-serif !important; color:var(--charcoal); }
    .stApp { background:var(--neutral); }
    [data-testid="stSidebar"] { background:var(--burgundy); }
    [data-testid="stSidebar"] * { color:var(--paper) !important; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label { padding:7px 10px; border-radius:8px; }
    [data-testid="stMetric"], .panel { background:var(--paper); border:1px solid rgba(100,36,47,.12); border-radius:14px; padding:16px; }
    [data-testid="stMetricValue"] { color:var(--burgundy); font-weight:700; }
    .page-title { color:var(--burgundy); font-size:2rem; font-weight:700; margin:0 0 .25rem; }
    .subtle { color:#6f6565; }
    .source-chip { display:inline-block; padding:3px 8px; border-radius:12px; background:#efe5e3; color:var(--burgundy); font-size:.82rem; margin:2px; }
    .stButton>button[kind="primary"] { background:var(--crimson); border-color:var(--crimson); color:white; border-radius:9px; }
    .stButton>button { border-radius:9px; transition:transform .15s ease, box-shadow .15s ease; }
    .stButton>button:hover { transform:translateY(-1px); box-shadow:0 4px 12px #64242f22; }
    [data-testid="stDataFrame"] { border-radius:10px; overflow:hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

PAGES = [
    "Dashboard", "AI Chat Workspace", "Knowledge Base", "Document Intelligence",
    "Retrieval Explorer", "Knowledge Relationship Explorer", "AI Agent Control Center",
    "Analytics & Evaluation", "Conversation & Memory Manager", "Settings & Configuration",
]


def page_header(title: str, subtitle: str = "") -> None:
    st.markdown(f'<div class="page-title">{html.escape(title)}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="subtle">{html.escape(subtitle)}</div>', unsafe_allow_html=True)
    st.write("")


def query_df(sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    with db_connection() as conn:
        return [dict(row) for row in conn.execute(sql, params).fetchall()]


def document_records() -> list[dict[str, Any]]:
    return query_df("SELECT * FROM documents ORDER BY created_at DESC")


def display_result(row: dict[str, Any], index: int | None = None) -> None:
    title = row.get("document_name", "Source")
    page = f" · p. {row['page']}" if row.get("page") else ""
    section = f" · {row['section']}" if row.get("section") else ""
    st.markdown(f"**{f'{index}. ' if index else ''}{html.escape(str(title))}**{page}{section}")
    score = row.get("rerank_score", row.get("rrf_score", row.get("vector_score")))
    if score is not None:
        st.caption(f"Score: {float(score):.4f} · Chunk: {row.get('id', row.get('chunk_id', ''))}")
    if row.get("chunk_role"):
        st.caption(f"Chunk role: {row['chunk_role']}")
    st.write(str(row.get("text", "")))


def conversation_create(title: str = "New conversation") -> str:
    conversation_id = str(uuid.uuid4())
    now = utc_now()
    with db_connection() as conn:
        conn.execute("INSERT INTO conversations(id,title,created_at,updated_at) VALUES(?,?,?,?)",
                     (conversation_id, title[:100], now, now))
    return conversation_id


def add_message(conversation_id: str, role: str, content: str, sources: Sequence[dict[str, Any]] = (), metadata: dict[str, Any] | None = None) -> str:
    message_id = str(uuid.uuid4())
    with db_connection() as conn:
        conn.execute("INSERT INTO messages(id,conversation_id,role,content,sources,created_at,metadata) VALUES(?,?,?,?,?,?,?)",
                     (message_id, conversation_id, role, content, safe_json(list(sources)), utc_now(), safe_json(metadata or {})))
        if role == "user":
            conn.execute(
                "UPDATE conversations SET title=? WHERE id=? AND title='New conversation'",
                (content.strip().replace("\n", " ")[:80] or "New conversation", conversation_id),
            )
        conn.execute("UPDATE conversations SET updated_at=? WHERE id=?", (utc_now(), conversation_id))
    return message_id


def retrieve_memory_context(query: str, limit: int = 4) -> str:
    memories = query_df("SELECT id,content FROM memories ORDER BY created_at DESC")
    candidates = [{"id": row["id"], "text": row["content"]} for row in memories]
    relevant = bm25_search(query, candidates, limit)
    return "\n".join(f"- {row['text']}" for row in relevant)


def recent_history(conversation_id: str) -> list[dict[str, str]]:
    return query_df("SELECT role,content FROM messages WHERE conversation_id=? ORDER BY created_at DESC LIMIT 10",
                    (conversation_id,))[::-1]


# ---------------------------------------------------------------------------
# Page 1: dashboard
# ---------------------------------------------------------------------------


def render_dashboard() -> None:
    page_header("System overview", "Live operational metrics from this installation.")
    try:
        docs = query_df("SELECT COUNT(*) AS n FROM documents WHERE status='indexed'")[0]["n"]
        chunks = query_df("SELECT COUNT(*) AS n FROM chunks")[0]["n"]
        queries = query_df("SELECT COUNT(*) AS n FROM retrieval_logs")[0]["n"]
        latencies = query_df("SELECT AVG(latency_ms) AS avg FROM retrieval_logs")[0]["avg"]
        assistant_data = query_df("SELECT metadata FROM messages WHERE role='assistant'")
        generation_times = []
        supported, checked = 0, 0
        for item in assistant_data:
            try:
                message_metadata = json.loads(item["metadata"])
                if isinstance(message_metadata, dict) and message_metadata.get("generation_ms") is not None:
                    generation_times.append(float(message_metadata["generation_ms"]))
                validation = message_metadata.get("validation", {}) if isinstance(message_metadata, dict) else {}
                if validation.get("supported_claims") is not None:
                    supported += int(validation["supported_claims"])
                    checked += int(validation.get("claims_checked", 0))
            except (TypeError, ValueError, json.JSONDecodeError, AttributeError):
                continue
        usage = query_df("SELECT COALESCE(SUM(total_tokens),0) AS total, COUNT(*) AS n FROM token_usage")[0]
        response_latency = sum(generation_times) / len(generation_times) if generation_times else None
        cols = st.columns(5)
        for col, label, value in zip(
            cols,
            ["Indexed documents", "Indexed chunks", "Recorded queries", "Avg retrieval latency", "Groq tokens"],
            [docs, chunks, queries, f"{latencies:.0f} ms" if latencies else "—",
             f"{usage['total']:,}" if usage["n"] else "—"],
        ):
            col.metric(label, value)
        extra, _ = st.columns([1, 3])
        extra.metric("Average generation latency", f"{response_latency:.0f} ms" if response_latency else "—")
        st.metric("NLI-supported claims", f"{supported}/{checked}" if checked else "Not evaluated")
    except sqlite3.Error as exc:
        st.error(f"Could not read dashboard metrics: {exc}")
    left, right = st.columns(2)
    with left:
        st.subheader("Storage health")
        try:
            st.success(f"SQLite: connected · {DB_PATH}")
        except Exception as exc:
            st.error(f"SQLite unavailable: {exc}")
        try:
            qdrant_client = get_qdrant_client()
            st.success(f"Qdrant local: connected · {QDRANT_DIR}")
            names = [item.name for item in qdrant_client.get_collections().collections]
            st.caption("Collection: " + (COLLECTION if COLLECTION in names else "not initialized yet"))
        except Exception as exc:
            st.warning(f"Qdrant unavailable: {exc}")
        st.caption(f"Groq key: {'configured' if get_groq_api_key() else 'not configured'}")
    with right:
        st.subheader("Recent documents")
        rows = query_df("SELECT name,status,created_at FROM documents ORDER BY created_at DESC LIMIT 6")
        if rows:
            st.dataframe(rows, width="stretch", hide_index=True)
        else:
            st.info("No documents have been added.")
    a, b = st.columns(2)
    with a:
        st.subheader("Retrieval activity")
        rows = query_df("SELECT query,latency_ms,result_count,created_at FROM retrieval_logs ORDER BY created_at DESC LIMIT 8")
        if rows:
            st.dataframe(rows, width="stretch", hide_index=True)
        else:
            st.info("No retrieval activity recorded.")
    with b:
        st.subheader("Recent conversations")
        rows = query_df("SELECT title,updated_at FROM conversations ORDER BY updated_at DESC LIMIT 8")
        st.dataframe(rows, width="stretch", hide_index=True) if rows else st.info("No conversations yet.")


# ---------------------------------------------------------------------------
# Page 2: chat workspace
# ---------------------------------------------------------------------------


def render_chat() -> None:
    page_header("AI chat workspace", "Ask questions grounded in your indexed documents.")
    if not get_groq_api_key():
        st.error(groq_key_setup_message())
    conversations = query_df("SELECT id,title,memory_enabled FROM conversations ORDER BY updated_at DESC LIMIT 100")
    if not conversations:
        conversation_create()
        conversations = query_df("SELECT id,title,memory_enabled FROM conversations ORDER BY updated_at DESC LIMIT 100")
    labels = {row["id"]: row["title"] for row in conversations}
    if st.session_state.get("conversation_id") not in labels:
        st.session_state.conversation_id = conversations[0]["id"]
    with st.sidebar:
        st.subheader("Conversations")
        if st.button("＋ New conversation", width="stretch"):
            new_conversation_id = conversation_create()
            st.session_state.conversation_id = new_conversation_id
            st.session_state.chat_selected_conversation = new_conversation_id
            st.rerun()
        if st.session_state.get("chat_selected_conversation") not in labels:
            st.session_state.chat_selected_conversation = st.session_state.conversation_id
        selected = st.selectbox(
            "Open conversation", list(labels), format_func=lambda key: labels[key],
            key="chat_selected_conversation",
        )
        st.session_state.conversation_id = selected
        current_conversation = next(row for row in conversations if row["id"] == selected)
        memory_key = f"memory_enabled_{selected}"
        if memory_key not in st.session_state:
            st.session_state[memory_key] = bool(current_conversation["memory_enabled"])
        memory_enabled = st.toggle("Use conversation memory", key=memory_key)
        with db_connection() as conn:
            conn.execute("UPDATE conversations SET memory_enabled=? WHERE id=?",
                         (int(memory_enabled), selected))
        document_rows = query_df("SELECT id,name FROM documents WHERE status='indexed' ORDER BY name")
        selected_doc = st.selectbox("Knowledge scope", ["All documents"] + [row["id"] for row in document_rows],
                                    format_func=lambda key: "All documents" if key == "All documents" else next(row["name"] for row in document_rows if row["id"] == key))
        top_k = st.slider("Source chunks", 1, 12, int(get_setting("retrieval_top_k", 5)))
        configured_reranker = str(get_setting("reranker_model", DEFAULT_RERANKER_MODEL))
        default_mode = 0 if model_weights_cached(configured_reranker) else 1
        rag_mode = st.selectbox("RAG mode", ["Hybrid + rerank", "Hybrid only"], index=default_mode)
        if default_mode and rag_mode == "Hybrid only":
            st.caption("Configured reranker weights are not cached; hybrid-only avoids a large first-use download.")
    conversation_id = st.session_state.conversation_id
    messages = query_df("SELECT * FROM messages WHERE conversation_id=? ORDER BY created_at", (conversation_id,))
    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            try:
                sources = json.loads(message["sources"])
            except json.JSONDecodeError as exc:
                LOGGER.warning("Unable to decode sources for message %s: %s", message["id"], exc)
                sources = []
            if sources:
                with st.expander("Sources and retrieved context"):
                    for index, source in enumerate(sources, 1):
                        display_result(source, index)
            if message["role"] == "assistant":
                try:
                    check = json.loads(message["metadata"]).get("validation", {})
                    if check.get("nli_status"):
                        st.caption(f"Evidence check: {check['nli_status']}")
                except (TypeError, json.JSONDecodeError, AttributeError) as exc:
                    LOGGER.warning("Unable to decode validation metadata for message %s: %s", message["id"], exc)
                rating = st.feedback("thumbs", key=f"feedback_{message['id']}")
                if rating is not None and not st.session_state.get(f"saved_{message['id']}"):
                    with db_connection() as conn:
                        conn.execute("INSERT INTO feedback VALUES(?,?,?,?,?)",
                                     (str(uuid.uuid4()), message["id"], 1 if rating == 1 else -1, "", utc_now()))
                    st.session_state[f"saved_{message['id']}"] = True
                    st.toast("Feedback saved")
    uploaded = st.file_uploader("Attach and index a document", type=["pdf", "docx", "txt", "csv", "xlsx", "pptx"], key=f"chat_upload_{conversation_id}")
    if uploaded and st.button("Index attachment", key=f"index_chat_{conversation_id}"):
        try:
            with st.spinner("Extracting, embedding, and indexing…"):
                _, created = process_source(uploaded.name, uploaded.getvalue())
            st.success("Document indexed." if created else "This document is already in the knowledge base.")
            st.rerun()
        except Exception as exc:
            st.error(f"Indexing failed: {exc}")
    prompt = st.chat_input("Ask a question about your knowledge base")
    regenerating = False
    if not prompt and st.session_state.get("regenerate_prompt"):
        prompt = st.session_state.pop("regenerate_prompt")
        regenerating = True
    if prompt:
        if not regenerating:
            add_message(conversation_id, "user", prompt)
        history = recent_history(conversation_id) if memory_enabled else []
        memory_context = retrieve_memory_context(prompt) if memory_enabled else ""
        if regenerating:
            if history and history[-1]["role"] == "assistant":
                history = history[:-1]
            if history and history[-1]["role"] == "user" and history[-1]["content"] == prompt:
                history = history[:-1]
        elif not regenerating and history:
            history = history[:-1]
        request_started = time.perf_counter()
        try:
            with st.spinner("Transforming query and retrieving evidence…"):
                transformation = transform_query(prompt, history, memory_context)
                search = retrieve_multi(
                    [transformation["rewritten"], *transformation["expanded"][:2],
                     *transformation["decomposition"][:1]],
                    transformation["rewritten"], top_k,
                    None if selected_doc == "All documents" else selected_doc,
                    apply_reranking=(rag_mode == "Hybrid + rerank"),
                )
                rows = search["final"] if rag_mode == "Hybrid + rerank" else search["fused"][:top_k]
                with db_connection() as conn:
                    conn.execute("INSERT INTO retrieval_logs VALUES(?,?,?,?,?,?,?)",
                                 (str(uuid.uuid4()), conversation_id, prompt, search["latency_ms"], len(rows),
                                  safe_json({"rewritten": transformation["rewritten"]}), utc_now()))
                if not rows:
                    answer = "I could not find relevant evidence in the selected knowledge base. Please index documents or try a more specific query."
                    selected_sources = []
                    usage = None
                    generation_ms = 0.0
                else:
                    generation_started = time.perf_counter()
                    token_stream, selected_sources, usage = generate_answer(
                        prompt, rows, history, stream=True, memory_context=memory_context,
                    )
                    answer = st.write_stream(token_stream)
                    record_token_usage(usage, "chat_answer", conversation_id)
                    generation_ms = (time.perf_counter() - generation_started) * 1000
                    validation = validate_answer(answer, selected_sources)
                    if validation["invalid_citations"]:
                        answer += "\n\nSome generated citations did not match retrieved evidence; please verify the cited material."
                    if validation["citation_count"] == 0:
                        answer += "\n\nNo source citation was returned for this answer."
                    if validation["supported_claims"] is not None and validation["supported_claims"] < validation["claims_checked"]:
                        answer += "\n\nEvidence validation could not confirm every claim; treat unsupported details as uncertain."
                end_to_end_ms = (time.perf_counter() - request_started) * 1000
            add_message(conversation_id, "assistant", answer, selected_sources,
                        {
                            "generation_ms": generation_ms,
                            "end_to_end_ms": end_to_end_ms,
                            "token_usage": usage if isinstance(usage, dict) else {},
                            "transformation": transformation,
                            "validation": validation if rows else {},
                        })
            if usage is not None:
                st.caption(f"Completed in {end_to_end_ms:.0f} ms · {len(selected_sources)} source chunks")
            st.rerun()
        except Exception as exc:
            LOGGER.exception("Chat request failed")
            st.error(f"Unable to complete the request: {exc}")

    if messages:
        export = "\n\n".join(f"{message['role'].upper()}\n{message['content']}" for message in messages)
        st.download_button("Export conversation", export, file_name="conversation.txt", mime="text/plain")
        assistant_messages = [message for message in messages if message["role"] == "assistant"]
        if assistant_messages and st.button("Regenerate latest answer"):
            last_user = next((message["content"] for message in reversed(messages) if message["role"] == "user"), None)
            if last_user:
                st.session_state.regenerate_prompt = last_user
                st.rerun()


# ---------------------------------------------------------------------------
# Page 3: knowledge base
# ---------------------------------------------------------------------------


def render_knowledge_base() -> None:
    page_header("Knowledge base", "Add, search, inspect, re-index, and remove source documents.")
    with st.form("upload_form", clear_on_submit=True):
        files = st.file_uploader("Upload documents", type=["pdf", "docx", "txt", "csv", "xlsx", "xlsm", "pptx", "html", "htm"], accept_multiple_files=True)
        category = st.text_input("Category")
        tags_text = st.text_input("Tags (comma separated)")
        submitted = st.form_submit_button("Index documents", type="primary")
    if submitted and files:
        for file in files:
            try:
                with st.spinner(f"Indexing {file.name}…"):
                    _, created = process_source(file.name, file.getvalue(), category, [tag.strip() for tag in tags_text.split(",") if tag.strip()])
                st.success(f"{file.name}: {'indexed' if created else 'duplicate skipped'}")
            except Exception as exc:
                st.error(f"{file.name}: {exc}")
    with st.form("website_form"):
        website_url = st.text_input("Website URL")
        add_website = st.form_submit_button("Fetch and index website")
    if add_website and website_url:
        try:
            with st.spinner("Fetching and indexing website…"):
                website_name, website_content = fetch_website(website_url)
                _, created = process_source(website_name, website_content, "Website", [website_url])
            st.success("Website indexed." if created else "This page is already indexed.")
        except Exception as exc:
            st.error(f"Website indexing failed: {exc}")
    if st.button("Retry incomplete deletions"):
        pending = query_df("SELECT id FROM documents WHERE status='deleting'")
        for row in pending:
            try:
                delete_document(row["id"])
                st.success(f"Completed deletion {row['id']}")
            except Exception as exc:
                st.error(f"Could not finish deletion {row['id']}: {exc}")
    search = st.text_input("Search documents by name, category, or tag")
    docs = document_records()
    if search:
        query = search.lower()
        docs = [doc for doc in docs if query in doc["name"].lower() or query in doc["category"].lower() or query in doc["tags"].lower()]
    if docs:
        for doc in docs:
            with st.expander(f"{doc['name']} · {doc['status']}"):
                st.write(f"Type: {doc['file_type']} · Category: {doc['category'] or '—'} · Added: {doc['created_at']}")
                st.write(f"Tags: {', '.join(json.loads(doc['tags'] or '[]')) or '—'}")
                if doc["error"]:
                    st.error(doc["error"])
                file_path = Path(doc["file_path"]) if doc["file_path"] else None
                if file_path and file_path.exists():
                    st.download_button("Download original", file_path.read_bytes(), file_name=doc["name"], key=f"download_{doc['id']}")
                col1, col2 = st.columns(2)
                if col1.button("Re-index", key=f"reindex_{doc['id']}"):
                    if file_path and file_path.exists():
                        try:
                            content = file_path.read_bytes()
                            process_source(
                                doc["name"], content, doc["category"],
                                json.loads(doc["tags"] or "[]"), force_reindex=True,
                            )
                            st.success("Re-indexed document.")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Re-indexing failed: {exc}")
                    else:
                        st.error("Original file is missing; re-upload it to index.")
                if col2.button("Delete", key=f"delete_{doc['id']}"):
                    try:
                        delete_document(doc["id"])
                        st.success("Document and indexed chunks deleted.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Deletion incomplete and marked for retry: {exc}")
    else:
        st.info("Your knowledge base is empty. Upload documents to begin.")


# ---------------------------------------------------------------------------
# Page 4: document intelligence
# ---------------------------------------------------------------------------


def render_document_intelligence() -> None:
    page_header("Document intelligence", "Inspect extracted structure, text, metadata, and individual chunks.")
    docs = query_df("SELECT id,name,status,file_path,metadata,error FROM documents ORDER BY created_at DESC")
    if not docs:
        st.info("Index a document to inspect it.")
        return
    selected_id = st.selectbox("Document", [doc["id"] for doc in docs], format_func=lambda key: next(doc["name"] for doc in docs if doc["id"] == key))
    selected = next(doc for doc in docs if doc["id"] == selected_id)
    if selected["error"]:
        st.error(selected["error"])
    path = Path(selected["file_path"]) if selected["file_path"] else None
    if path and path.exists():
        st.download_button("Download original", path.read_bytes(), file_name=selected["name"])
        if path.suffix.lower() == ".pdf":
            st.caption("PDF preview is available through the original download.")
    metadata = json.loads(selected["metadata"] or "{}")
    st.json(metadata)
    chunks = query_df("SELECT id,parent_id,text,page,section,ordinal,metadata FROM chunks WHERE document_id=? ORDER BY ordinal", (selected_id,))
    if chunks:
        st.caption(f"{len(chunks)} stored chunks · source page numbers shown when available")
        text_query = st.text_input("Search within document")
        if text_query:
            chunks = [chunk for chunk in chunks if text_query.lower() in chunk["text"].lower()]
        for chunk in chunks:
            with st.expander(f"Chunk {chunk['ordinal'] + 1} · page {chunk['page'] or 'n/a'} · {chunk['section'] or 'No section'}"):
                st.code(chunk["id"])
                st.caption(f"Parent: {chunk['parent_id'] or 'none'}")
                st.write(chunk["text"])
                st.json(json.loads(chunk["metadata"] or "{}"))
    else:
        st.info("No chunks are available for this document.")


# ---------------------------------------------------------------------------
# Page 5: retrieval explorer
# ---------------------------------------------------------------------------


def render_retrieval_explorer() -> None:
    page_header("Retrieval explorer", "Inspect live query transformation, hybrid fusion, and reranking.")
    if not get_groq_api_key():
        st.error(groq_key_setup_message())
    configured_reranker = str(get_setting("reranker_model", DEFAULT_RERANKER_MODEL))
    if not model_weights_cached(configured_reranker):
        st.warning("The configured reranker is not cached; running this full pipeline may download model weights.")
    docs = query_df("SELECT id,name FROM documents WHERE status='indexed' ORDER BY name")
    scope = st.selectbox("Metadata filter", ["All documents"] + [doc["id"] for doc in docs],
                         format_func=lambda key: "All documents" if key == "All documents" else next(doc["name"] for doc in docs if doc["id"] == key))
    query = st.text_input("Query")
    top_k = st.slider("Top-K", 1, 20, int(get_setting("retrieval_top_k", 5)))
    if st.button("Run complete pipeline", type="primary", disabled=not query):
        try:
            with st.spinner("Running query transformation, vector/BM25 retrieval, fusion, and reranking…"):
                transformation = transform_query(query, [])
                search = retrieve_multi(
                    [transformation["rewritten"], *transformation["expanded"][:2],
                     *transformation["decomposition"][:1]],
                    transformation["rewritten"], top_k,
                    None if scope == "All documents" else scope,
                )
            st.write(f"**Original:** {query}")
            st.write(f"**Rewritten:** {transformation['rewritten']} · {transformation['status']}")
            st.write("**Expanded queries:** " + " · ".join(transformation["expanded"]))
            st.write("**Decomposition:** " + " · ".join(transformation["decomposition"]))
            st.metric("Total retrieval", f"{search['latency_ms']:.0f} ms")
            timings = st.columns(4)
            timings[0].metric("Vector", f"{search['vector_ms']:.1f} ms")
            timings[1].metric("BM25", f"{search['bm25_ms']:.1f} ms")
            timings[2].metric("RRF fusion", f"{search['fusion_ms']:.1f} ms")
            timings[3].metric("Reranking", f"{search['rerank_ms']:.1f} ms")
            for title, key in [("Vector search", "vector"), ("BM25 keyword search", "bm25"), ("RRF fusion", "fused"), ("Cross-encoder reranking (final)", "final")]:
                with st.expander(f"{title} · {len(search[key])} results", expanded=key == "final"):
                    if search[key]:
                        for index, row in enumerate(search[key], 1):
                            display_result(row, index)
                    else:
                        st.info("No results for this retrieval stage.")
        except Exception as exc:
            st.error(f"Retrieval pipeline failed: {exc}")


# ---------------------------------------------------------------------------
# Page 6: metadata-based relationship explorer
# ---------------------------------------------------------------------------


def render_relationships() -> None:
    page_header("Knowledge relationship explorer", "Lightweight connections inferred from shared metadata and extracted terms—not full Graph RAG.")
    chunks = all_chunks()
    if not chunks:
        st.info("Relationship data is unavailable until documents are indexed.")
        return
    terms_by_doc: dict[str, set[str]] = defaultdict(set)
    names: dict[str, str] = {}
    for row in chunks:
        doc_id = row["document_id"]
        names[doc_id] = row["document_name"]
        terms = [term for term in tokenize(row["text"]) if len(term) > 5]
        terms_by_doc[doc_id].update(terms)
    search = st.text_input("Find an entity or phrase")
    if search:
        matches = []
        needle = search.lower()
        for doc_id, terms in terms_by_doc.items():
            common = sorted(term for term in terms if needle in term)
            if common or needle in names[doc_id].lower():
                matches.append((doc_id, common))
        if matches:
            for doc_id, terms in matches:
                st.markdown(f"**{html.escape(names[doc_id])}**")
                if terms:
                    st.caption("Matched extracted terms: " + ", ".join(terms[:15]))
                related = []
                for other_id, other_terms in terms_by_doc.items():
                    if other_id == doc_id:
                        continue
                    overlap = terms_by_doc[doc_id] & other_terms
                    if overlap:
                        related.append((len(overlap), other_id, sorted(overlap)))
                for score, other_id, shared in sorted(related, reverse=True)[:5]:
                    st.write(f"↔ {names[other_id]} · {score} shared terms: {', '.join(shared[:8])}")
        else:
            st.info("No matching indexed entity or document terms found.")
    else:
        st.info("Enter a term to explore document connections based on shared indexed vocabulary.")
    st.caption("Entity and relationship extraction with Groq has not been run; these connections are lexical metadata-derived only.")


# ---------------------------------------------------------------------------
# Page 7: agent control center
# ---------------------------------------------------------------------------


def render_agents() -> None:
    page_header("AI agent control center", "Run real retrieval and document analysis workflows with recorded execution status.")
    st.caption("Workflow routing is selected explicitly here; autonomous LLM planning is not enabled.")
    action = st.selectbox("Workflow", ["Retrieve evidence", "Summarize a document", "Compare two documents"])
    docs = query_df("SELECT id,name FROM documents WHERE status='indexed' ORDER BY name")
    if action == "Retrieve evidence":
        query = st.text_input("Task query")
        if st.button("Execute workflow", type="primary", disabled=not query):
            started = time.perf_counter()
            try:
                st.write("**Workflow Router** · selected Retrieval Agent")
                log_agent("Workflow Router", "selected", "Selected retrieval workflow", (time.perf_counter() - started) * 1000)
                stage = time.perf_counter()
                result = retrieve(query, int(get_setting("retrieval_top_k", 5)))
                duration = (time.perf_counter() - stage) * 1000
                log_agent("Retrieval Agent", "success", f"Retrieved {len(result['final'])} ranked chunks", duration)
                st.success(f"Retrieval completed in {duration:.0f} ms")
                for index, row in enumerate(result["final"], 1):
                    display_result(row, index)
            except Exception as exc:
                log_agent("Retrieval Agent", "failed", str(exc), (time.perf_counter() - started) * 1000)
                st.error(f"Workflow failed: {exc}")
    elif action == "Summarize a document":
        if docs:
            doc_id = st.selectbox("Document", [doc["id"] for doc in docs], format_func=lambda key: next(doc["name"] for doc in docs if doc["id"] == key))
            if st.button("Execute workflow", type="primary"):
                started = time.perf_counter()
                try:
                    log_agent("Workflow Router", "selected", "Selected document analysis workflow", 0)
                    chunks = all_chunks(doc_id)
                    context, _ = build_context(chunks, 12000)
                    response = get_groq_client().chat.completions.create(
                        model=groq_model(),
                        messages=[{"role": "system", "content": "Summarize only the provided source text. Mention limitations; do not invent facts."},
                                  {"role": "user", "content": f"Summarize this document:\n{context}"}],
                        temperature=0.2, max_completion_tokens=900,
                    )
                    answer = response.choices[0].message.content
                    if response.usage:
                        record_token_usage(response.usage.model_dump(exclude_none=True), "document_summary")
                    duration = (time.perf_counter() - started) * 1000
                    log_agent("Document Analysis Agent", "success", f"Summarized {len(chunks)} source chunks", duration)
                    st.markdown(answer or "The model returned an empty summary.")
                except Exception as exc:
                    log_agent("Document Analysis Agent", "failed", str(exc), (time.perf_counter() - started) * 1000)
                    st.error(f"Analysis failed: {exc}")
        else:
            st.info("Index at least one document first.")
    else:
        if len(docs) >= 2:
            labels = {doc["id"]: doc["name"] for doc in docs}
            first = st.selectbox("First document", list(labels), format_func=lambda key: labels[key], key="compare_first")
            second = st.selectbox("Second document", [key for key in labels if key != first], format_func=lambda key: labels[key], key="compare_second")
            if st.button("Execute comparison", type="primary"):
                started = time.perf_counter()
                try:
                    a, _ = build_context(all_chunks(first), 7000)
                    b, _ = build_context(all_chunks(second), 7000)
                    response = get_groq_client().chat.completions.create(
                        model=groq_model(), temperature=0.2, max_completion_tokens=1000,
                        messages=[{"role": "system", "content": "Compare only the evidence provided. Identify similarities, differences, and unsupported or unavailable information."},
                                  {"role": "user", "content": f"Document A:\n{a}\n\nDocument B:\n{b}"}],
                    )
                    if response.usage:
                        record_token_usage(response.usage.model_dump(exclude_none=True), "document_comparison")
                    duration = (time.perf_counter() - started) * 1000
                    log_agent("Document Analysis Agent", "success", f"Compared documents {first} and {second}", duration)
                    st.markdown(response.choices[0].message.content or "")
                except Exception as exc:
                    log_agent("Document Analysis Agent", "failed", str(exc), (time.perf_counter() - started) * 1000)
                    st.error(f"Comparison failed: {exc}")
        else:
            st.info("At least two indexed documents are required for comparison.")
    logs = query_df("SELECT agent,status,detail,duration_ms,created_at FROM agent_logs ORDER BY created_at DESC LIMIT 30")
    st.subheader("Execution history")
    st.dataframe(logs, width="stretch", hide_index=True) if logs else st.info("No agent workflows have run.")


# ---------------------------------------------------------------------------
# Page 8: analytics and evaluations
# ---------------------------------------------------------------------------


def render_analytics() -> None:
    page_header("Analytics & evaluation", "Measured operational statistics and explicitly labeled evidence heuristics.")
    retrieval = query_df("SELECT AVG(latency_ms) AS avg, COUNT(*) AS n FROM retrieval_logs")[0]
    feedback_rows = query_df("SELECT rating FROM feedback")
    positive = sum(1 for row in feedback_rows if row["rating"] > 0)
    usage_row = query_df(
        "SELECT COALESCE(SUM(prompt_tokens),0) AS prompt, "
        "COALESCE(SUM(completion_tokens),0) AS completion, "
        "COALESCE(SUM(total_tokens),0) AS total FROM token_usage"
    )[0]
    metrics = st.columns(5)
    metrics[0].metric("Retrieval runs", retrieval["n"])
    metrics[1].metric("Mean retrieval latency", f"{retrieval['avg']:.0f} ms" if retrieval["avg"] else "—")
    metrics[2].metric("Feedback responses", len(feedback_rows))
    metrics[3].metric("Positive feedback", f"{positive}/{len(feedback_rows)}" if feedback_rows else "—")
    metrics[4].metric("Recorded Groq tokens", f"{usage_row['total']:,}" if usage_row["total"] else "—")
    st.caption("Feedback is user sentiment, not an answer-accuracy or faithfulness score.")
    st.subheader("Run a query-level evidence evaluation")
    query = st.text_input("Evaluation query", key="eval_query")
    if st.button("Evaluate answer", disabled=not query):
        try:
            started = time.perf_counter()
            result = retrieve(query, int(get_setting("retrieval_top_k", 5)))
            answer, sources, usage = generate_answer(query, result["final"], [])
            record_token_usage(usage, "evaluation")
            validation = validate_answer(answer, sources)
            lexical = len(set(tokenize(query)) & set(tokenize(" ".join(row["text"] for row in sources)))) / max(1, len(set(tokenize(query))))
            evaluation = {
                "retrieval_top_k_fill_ratio": round(min(1.0, len(sources) / max(1, int(get_setting("retrieval_top_k", 5)))), 3),
                "query_term_coverage_heuristic": round(lexical, 3),
                "nli_validation": validation,
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                "token_usage": usage,
                "note": "Heuristic proxies are not RAGAS scores or ground-truth accuracy.",
            }
            with db_connection() as conn:
                conn.execute("INSERT INTO evaluations VALUES(?,?,?,?,?)",
                             (str(uuid.uuid4()), query, answer, safe_json(evaluation), utc_now()))
            st.markdown(answer)
            st.json(evaluation)
        except Exception as exc:
            st.error(f"Evaluation failed: {exc}")
    history = query_df("SELECT query,metrics,created_at FROM evaluations ORDER BY created_at DESC LIMIT 30")
    st.subheader("Evaluation history")
    for item in history:
        with st.expander(f"{item['created_at']} · {item['query'][:100]}"):
            st.json(json.loads(item["metrics"]))


# ---------------------------------------------------------------------------
# Page 9: conversation and memory manager
# ---------------------------------------------------------------------------


def render_memory_manager() -> None:
    page_header("Conversation & memory manager", "Review persistent conversations and explicitly managed notes.")
    conversations = query_df("SELECT id,title,created_at,updated_at,memory_enabled FROM conversations ORDER BY updated_at DESC")
    st.subheader("Conversation history")
    if conversations:
        st.dataframe(conversations, width="stretch", hide_index=True)
        selected = st.selectbox("Inspect conversation", [row["id"] for row in conversations],
                                format_func=lambda key: next(row["title"] for row in conversations if row["id"] == key))
        history = query_df("SELECT role,content,created_at FROM messages WHERE conversation_id=? ORDER BY created_at", (selected,))
        for row in history[-20:]:
            with st.expander(f"{row['role']} · {row['created_at']}"):
                st.write(row["content"])
        if st.button("Delete conversation", type="secondary"):
            with db_connection() as conn:
                conn.execute("DELETE FROM conversations WHERE id=?", (selected,))
            st.success("Conversation deleted.")
            st.rerun()
    else:
        st.info("No conversations stored.")
    st.subheader("Long-term memory notes")
    with st.form("memory_form", clear_on_submit=True):
        content = st.text_area("Add a preference or note (do not enter sensitive personal information)")
        kind = st.selectbox("Memory type", ["preference", "project_context", "note"])
        save = st.form_submit_button("Save memory")
    if save and content.strip():
        with db_connection() as conn:
            conn.execute("INSERT INTO memories(id,conversation_id,content,kind,created_at) VALUES(?,?,?,?,?)",
                         (str(uuid.uuid4()), None, content.strip(), kind, utc_now()))
        st.success("Memory saved.")
    memories = query_df("SELECT * FROM memories ORDER BY created_at DESC")
    if memories:
        for memory in memories:
            col1, col2 = st.columns([5, 1])
            edited = col1.text_input("Memory", memory["content"], key=f"memory_{memory['id']}", label_visibility="collapsed")
            if col2.button("Delete", key=f"memory_delete_{memory['id']}"):
                with db_connection() as conn:
                    conn.execute("DELETE FROM memories WHERE id=?", (memory["id"],))
                st.rerun()
            if edited != memory["content"]:
                with db_connection() as conn:
                    conn.execute("UPDATE memories SET content=? WHERE id=?", (edited, memory["id"]))
    else:
        st.caption("No persistent memory notes. Memory is never automatically extracted from conversations.")


# ---------------------------------------------------------------------------
# Page 10: settings and application router
# ---------------------------------------------------------------------------


def render_settings() -> None:
    page_header("Settings & configuration", "Changes are persisted locally. Groq credentials are read from the environment, project .env, or Streamlit secrets and are never displayed.")
    with st.form("settings_form"):
        model = st.text_input("Groq model", str(get_setting("groq_model", DEFAULT_GROQ_MODEL)))
        embedding = st.text_input("Embedding model", embedding_model_name())
        reranker = st.text_input("Reranker model", str(get_setting("reranker_model", DEFAULT_RERANKER_MODEL)))
        strategy = st.selectbox("Chunking strategy", ["recursive", "sentence", "semantic", "parent-child"],
                                index=["recursive", "sentence", "semantic", "parent-child"].index(str(get_setting("chunking_strategy", "recursive"))))
        size = st.number_input("Chunk size (characters)", 200, 4000, int(get_setting("chunk_size", 900)), step=100)
        overlap = st.number_input("Chunk overlap", 0, 1000, int(get_setting("chunk_overlap", 120)), step=20)
        top_k = st.number_input("Retrieval top-K", 1, 30, int(get_setting("retrieval_top_k", 5)))
        rerank_top_k = st.number_input("Reranking top-K", 1, 30, int(get_setting("rerank_top_k", 5)))
        vector_weight = st.number_input("Vector RRF weight", 0.1, 5.0, float(get_setting("vector_weight", 1.0)), step=0.1)
        keyword_weight = st.number_input("BM25 RRF weight", 0.1, 5.0, float(get_setting("keyword_weight", 1.0)), step=0.1)
        similarity_threshold = st.slider("Minimum vector similarity", 0.0, 1.0, float(get_setting("similarity_threshold", 0.0)), step=0.05)
        submitted = st.form_submit_button("Save settings", type="primary")
    if submitted:
        if overlap >= size:
            st.error("Chunk overlap must be smaller than chunk size.")
        elif embedding.strip() != embedding_model_name() and query_df("SELECT id FROM documents WHERE status='indexed'"):
            st.error("Delete or re-index all indexed documents before changing the embedding model; existing vectors cannot be mixed.")
        else:
            try:
                if embedding.strip() != embedding_model_name():
                    qdrant = optional_import("qdrant_client")
                    if qdrant is not None:
                        client = get_qdrant_client()
                        collections = {item.name for item in client.get_collections().collections}
                        if COLLECTION in collections:
                            if client.count(collection_name=COLLECTION, exact=True).count:
                                raise RuntimeError("The vector collection is not empty. Remove its documents before changing the embedding model.")
                            client.delete_collection(COLLECTION)
                    with db_connection() as conn:
                        conn.execute("DELETE FROM settings WHERE key='indexed_embedding_model'")
                for key, value in {
                    "groq_model": model.strip(), "embedding_model": embedding.strip(),
                    "reranker_model": reranker.strip(), "chunking_strategy": strategy,
                    "chunk_size": int(size), "chunk_overlap": int(overlap),
                    "retrieval_top_k": int(top_k), "rerank_top_k": int(rerank_top_k),
                    "vector_weight": float(vector_weight), "keyword_weight": float(keyword_weight),
                    "similarity_threshold": float(similarity_threshold),
                }.items():
                    save_setting(key, value)
                st.success("Settings saved. Re-index documents after changing the chunking strategy.")
                st.rerun()
            except Exception as exc:
                st.error(f"Settings could not be applied safely: {exc}")
    st.subheader("Storage status")
    st.write(f"SQLite file: `{DB_PATH}` · {'present' if DB_PATH.exists() else 'missing'}")
    st.write(f"Original document directory: `{DOCUMENT_DIR}` · {sum(1 for _ in DOCUMENT_DIR.iterdir())} files")
    try:
        client = get_qdrant_client()
        collections = [item.name for item in client.get_collections().collections]
        st.write(f"Qdrant local storage: connected · collection(s): {', '.join(collections) or 'none initialized'}")
    except Exception as exc:
        st.error(f"Qdrant health check failed: {exc}")
    st.subheader("Groq API")
    if get_groq_api_key():
        st.success("API key configured · secret value hidden")
    else:
        st.error(groq_key_setup_message())
    st.caption(f"Configured Groq model: {groq_model()}")
    st.caption("The connection check sends a short prompt to Groq; it does not save the response or API key.")
    if st.button("Test Groq connection", disabled=not get_groq_api_key()):
        try:
            response = get_groq_client().chat.completions.create(
                model=groq_model(),
                messages=[{"role": "user", "content": "Reply with OK only."}],
                max_completion_tokens=8,
                temperature=0,
            )
            if response.choices and response.choices[0].message.content:
                st.success(f"Groq connection succeeded using {response.model or groq_model()}.")
            else:
                st.error("Groq responded but returned no message content.")
        except Exception as exc:
            error_message = str(exc)
            api_key = get_groq_api_key()
            if api_key:
                error_message = error_message.replace(api_key, "[redacted]")
            st.error(f"Groq connection failed ({type(exc).__name__}): {error_message}")
    reranker_name = str(get_setting("reranker_model", DEFAULT_RERANKER_MODEL))
    st.caption(
        "Embedding models cannot be changed while indexed documents exist; this prevents mixing incompatible vectors. "
        f"Reranker weights {'are cached' if model_weights_cached(reranker_name) else 'are not cached'}."
    )


def main() -> None:
    with st.sidebar:
        st.markdown("## ◆ RAG Intelligence")
        st.caption("Private local knowledge workspace")
        project_venv = APP_DIR / ".venv"
        if (project_venv / "pyvenv.cfg").is_file() and Path(sys.prefix).resolve() != project_venv.resolve():
            st.warning(
                "This Streamlit process is not using the project .venv. Run "
                r".\.venv\Scripts\python.exe -m streamlit run app.py"
            )
        page = st.radio("Navigation", PAGES, label_visibility="collapsed")
        st.divider()
        st.caption("Local persistence · Qdrant + SQLite")
    renderers = {
        PAGES[0]: render_dashboard,
        PAGES[1]: render_chat,
        PAGES[2]: render_knowledge_base,
        PAGES[3]: render_document_intelligence,
        PAGES[4]: render_retrieval_explorer,
        PAGES[5]: render_relationships,
        PAGES[6]: render_agents,
        PAGES[7]: render_analytics,
        PAGES[8]: render_memory_manager,
        PAGES[9]: render_settings,
    }
    try:
        renderers[page]()
    except Exception as exc:
        LOGGER.exception("Page rendering failed: %s", page)
        st.error(f"{page} could not be loaded: {exc}")


if __name__ == "__main__":
    main()
