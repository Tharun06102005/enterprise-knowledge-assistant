"""RAG pipeline: extraction, chunking, embedding, pgvector retrieval, and Groq generation."""

import logging
import math
import os
from pathlib import Path
from typing import Any

from pypdf import PdfReader
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Chunk
from app.settings_service import (
    DEFAULT_ASSISTANT_TONE,
    DEFAULT_COMPANY_NAME,
    get_tone_instruction,
)

logger = logging.getLogger(__name__)

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 100
DEFAULT_TOP_K = 4
DEFAULT_MIN_SIMILARITY = 0.25
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
NO_CONTEXT_MESSAGE = (
    "I could not find relevant information in the uploaded documents to answer your question."
)


class GroqModelNotFoundError(RuntimeError):
    """Raised when the configured GROQ_MODEL is unavailable or inaccessible."""


def raise_if_model_not_found(exc: Exception, model_name: str) -> None:
    """Translate Groq model-not-found errors into a clear configuration error."""
    from groq import NotFoundError

    if isinstance(exc, NotFoundError) or "model_not_found" in str(exc).lower():
        raise GroqModelNotFoundError(
            f"Groq model '{model_name}' was not found or is not accessible. "
            "Set the GROQ_MODEL environment variable to an available model "
            f"(for example, {DEFAULT_GROQ_MODEL})."
        ) from exc

SYSTEM_PROMPT = (
    "You are an enterprise knowledge assistant. Answer the user's question using ONLY "
    "the provided context excerpts. Cite the relevant source filename and page number "
    "in your answer when available. If the provided context does not contain enough "
    "information to answer the question, state clearly that you could not find relevant "
    "information in the provided documents instead of guessing."
)

_embedding_model: Any | None = None


def get_min_similarity() -> float:
    """Return the minimum cosine similarity required to consider a chunk relevant."""
    return float(os.getenv("RAG_MIN_SIMILARITY", str(DEFAULT_MIN_SIMILARITY)))


def get_groq_model() -> str:
    """Return the configured Groq chat model identifier."""
    return os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)


def get_embedding_model() -> Any:
    """Lazily load and cache the SentenceTransformer all-MiniLM-L6-v2 model."""
    global _embedding_model
    if _embedding_model is None:
        logger.info("Loading embedding model: %s", EMBEDDING_MODEL_NAME)
        from sentence_transformers import SentenceTransformer

        _embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _embedding_model


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Generate normalized 384-dimensional embeddings for a batch of texts."""
    if not texts:
        return []
    model = get_embedding_model()
    vectors = model.encode(texts, normalize_embeddings=True)
    return [vec.tolist() if hasattr(vec, "tolist") else list(vec) for vec in vectors]


def embed_query(question: str) -> list[float]:
    """Generate a normalized 384-dimensional embedding for a user question."""
    return embed_texts([question])[0]


def extract_pages(file_path: Path, extension: str) -> list[tuple[int, str]]:
    """Extract non-empty text page by page from a PDF or .txt file.

    Returns a list of ``(page_number, text)`` tuples using 1-based page numbers.
    """
    ext = extension.lower()
    if ext == ".pdf":
        reader = PdfReader(str(file_path))
        pages: list[tuple[int, str]] = []
        for page_number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append((page_number, text))
        return pages

    if ext == ".txt":
        text = file_path.read_text(encoding="utf-8", errors="replace").strip()
        return [(1, text)] if text else []

    raise ValueError(f"Unsupported file extension: {extension}")


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping character chunks, breaking at word boundaries when possible."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size.")

    normalized = " ".join(text.split())
    if not normalized:
        return []
    if len(normalized) <= chunk_size:
        return [normalized]

    chunks: list[str] = []
    start = 0
    length = len(normalized)
    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            split_at = normalized.rfind(" ", start, end)
            if split_at > start:
                end = split_at

        piece = normalized[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= length:
            break

        next_start = max(end - overlap, start + 1)
        if next_start < length and normalized[next_start] != " " and next_start > 0 and normalized[next_start - 1] != " ":
            word_boundary = normalized.rfind(" ", start, next_start + 1)
            if word_boundary > start:
                next_start = word_boundary + 1
        start = max(next_start, start + 1)

    return chunks


def extract_and_chunk_document(
    file_path: Path,
    source_filename: str,
    extension: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """Extract pages from an uploaded document and split them into indexed chunk dicts."""
    pages = extract_pages(file_path, extension)
    records: list[dict[str, Any]] = []
    chunk_index = 0

    for page_number, page_text in pages:
        for piece in chunk_text(page_text, chunk_size=chunk_size, overlap=overlap):
            records.append(
                {
                    "chunk_index": chunk_index,
                    "text": piece,
                    "page_number": page_number,
                    "source_filename": source_filename,
                }
            )
            chunk_index += 1

    return records


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two numeric vectors."""
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def retrieve_relevant_chunks(
    db: Session,
    query_embedding: list[float],
    top_k: int = DEFAULT_TOP_K,
    min_similarity: float | None = None,
) -> list[tuple[Chunk, float]]:
    """Retrieve up to ``top_k`` chunks ordered by cosine similarity descending.

    Uses native pgvector cosine distance on PostgreSQL and falls back to in-Python
    cosine similarity on non-PostgreSQL dialects (such as SQLite during unit tests).
    """
    threshold = get_min_similarity() if min_similarity is None else min_similarity
    dialect_name = db.get_bind().dialect.name

    if dialect_name == "postgresql":
        distance_expr = Chunk.embedding.cosine_distance(query_embedding)
        stmt = (
            select(Chunk, (1.0 - distance_expr).label("similarity"))
            .where(Chunk.embedding.is_not(None))
            .order_by(distance_expr.asc())
            .limit(top_k)
        )
        rows = db.execute(stmt).all()
        return [(chunk, float(sim)) for chunk, sim in rows if float(sim) >= threshold]

    chunks = db.scalars(select(Chunk).where(Chunk.embedding.is_not(None))).all()
    scored = [
        (chunk, _cosine_similarity(query_embedding, list(chunk.embedding)))
        for chunk in chunks
        if chunk.embedding is not None
    ]
    scored.sort(key=lambda item: item[1], reverse=True)
    return [(chunk, sim) for chunk, sim in scored[:top_k] if sim >= threshold]


def build_rag_system_prompt(
    company_name: str = DEFAULT_COMPANY_NAME,
    assistant_tone: str = DEFAULT_ASSISTANT_TONE,
) -> str:
    """Build the RAG system prompt incorporating configured company name and tone."""
    tone_instruction = get_tone_instruction(assistant_tone)
    return (
        f"You are the {company_name} knowledge assistant. {tone_instruction} "
        "Answer the user's question using ONLY the provided context excerpts. "
        "Cite the relevant source filename and page number in your answer when available. "
        "If the provided context does not contain enough information to answer the question, "
        "state clearly that you could not find relevant information in the provided documents "
        "instead of guessing."
    )


def build_rag_prompt(
    question: str,
    chunks: list[Chunk],
    company_name: str = DEFAULT_COMPANY_NAME,
    assistant_tone: str = DEFAULT_ASSISTANT_TONE,
) -> tuple[str, str]:
    """Build system and user prompts containing only the retrieved context excerpts."""
    context_blocks = [
        f"[Source {idx}: {chunk.source_filename}, Page {chunk.page_number}]\n{chunk.text}"
        for idx, chunk in enumerate(chunks, start=1)
    ]
    context_text = "\n\n".join(context_blocks)
    system_prompt = build_rag_system_prompt(
        company_name=company_name,
        assistant_tone=assistant_tone,
    )
    user_prompt = (
        f"Context:\n{context_text}\n\n"
        f"Question: {question}\n\n"
        "Answer using only the context above."
    )
    return system_prompt, user_prompt


def generate_answer(
    question: str,
    chunks: list[Chunk],
    company_name: str = DEFAULT_COMPANY_NAME,
    assistant_tone: str = DEFAULT_ASSISTANT_TONE,
) -> str:
    """Send the retrieved context and question to Groq (configurable via GROQ_MODEL)."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not configured.")

    from groq import Groq

    model_name = get_groq_model()
    system_prompt, user_prompt = build_rag_prompt(
        question,
        chunks,
        company_name=company_name,
        assistant_tone=assistant_tone,
    )
    client = Groq(api_key=api_key)
    try:
        completion = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
        )
    except Exception as exc:
        raise_if_model_not_found(exc, model_name)
        raise
    content = completion.choices[0].message.content
    if not content:
        raise ValueError("Groq returned an empty response.")
    return content.strip()


def extract_sources(chunks: list[Chunk]) -> list[dict[str, str | int | None]]:
    """Return deduplicated ``{filename, page}`` source dicts preserving retrieval order."""
    seen: set[tuple[str, int | None]] = set()
    sources: list[dict[str, str | int | None]] = []
    for chunk in chunks:
        key = (chunk.source_filename, chunk.page_number)
        if key not in seen:
            seen.add(key)
            sources.append({"filename": chunk.source_filename, "page": chunk.page_number})
    return sources
