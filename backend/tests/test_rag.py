"""Tests for the RAG extraction, chunking, retrieval, and POST /ask endpoint."""

from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import select
from sqlalchemy.dialects import postgresql

from app.main import app
from app.models import EMBEDDING_DIMENSION, Chunk, Document
from app.rag import (
    DEFAULT_GROQ_MODEL,
    GroqModelNotFoundError,
    NO_CONTEXT_MESSAGE,
    SYSTEM_PROMPT,
    build_rag_prompt,
    chunk_text,
    extract_pages,
    get_groq_model,
    raise_if_model_not_found,
)
from tests.conftest import make_pdf_bytes


def _basis_vector(index: int, scale: float = 1.0) -> list[float]:
    vec = [0.0] * EMBEDDING_DIMENSION
    vec[index] = scale
    return vec


def test_extract_pages_multipage_pdf(tmp_path: Path):
    pdf_path = tmp_path / "guide.pdf"
    pdf_path.write_bytes(make_pdf_bytes(["First page text.", "Second page text."]))

    pages = extract_pages(pdf_path, ".pdf")
    assert pages == [(1, "First page text."), (2, "Second page text.")]


def test_extract_pages_txt(tmp_path: Path):
    txt_path = tmp_path / "readme.txt"
    txt_path.write_text("Hello enterprise team.", encoding="utf-8")

    assert extract_pages(txt_path, ".txt") == [(1, "Hello enterprise team.")]


def test_chunk_text_creates_overlapping_chunks():
    text = " ".join(f"word{i}" for i in range(120))
    chunks = chunk_text(text, chunk_size=120, overlap=30)

    assert len(chunks) > 2
    assert all(len(c) <= 120 for c in chunks)
    # Adjacent chunks should share overlapping words
    first_words = set(chunks[0].split())
    second_words = set(chunks[1].split())
    assert len(first_words & second_words) > 0


def test_chunk_text_validates_arguments():
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=0, overlap=0)
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=50, overlap=50)


def test_ask_retrieves_top_4_chunks_and_cites_sources(
    test_db_session_factory, monkeypatch: pytest.MonkeyPatch
):
    session_factory, _upload_dir = test_db_session_factory
    with session_factory() as db:
        doc = Document(
            filename="policies.pdf",
            content_type="application/pdf",
            file_size=512,
            storage_path="/tmp/policies.pdf",
            status="indexed",
        )
        db.add(doc)
        db.flush()

        # Seed 5 chunks: 4 aligned with axis 0 (varying similarity) and 1 orthogonal
        seeded = [
            (0, "Leave policy A", 1, [0.99, 0.1] + [0.0] * (EMBEDDING_DIMENSION - 2)),
            (1, "Leave policy B", 2, [0.95, 0.2] + [0.0] * (EMBEDDING_DIMENSION - 2)),
            (2, "Leave policy C", 2, [0.90, 0.3] + [0.0] * (EMBEDDING_DIMENSION - 2)),
            (3, "Leave policy D", 3, [0.85, 0.4] + [0.0] * (EMBEDDING_DIMENSION - 2)),
            (4, "Leave policy E (should be 5th)", 4, [0.70, 0.7] + [0.0] * (EMBEDDING_DIMENSION - 2)),
            (5, "Unrelated cafeteria menu", 5, _basis_vector(2)),
        ]
        for idx, text, page, emb in seeded:
            db.add(
                Chunk(
                    document_id=doc.id,
                    chunk_index=idx,
                    text=text,
                    page_number=page,
                    source_filename="policies.pdf",
                    embedding=emb,
                )
            )
        db.commit()

    monkeypatch.setattr("app.main.embed_query", lambda _q: _basis_vector(0))
    captured: dict[str, object] = {}

    def fake_generate_answer(question: str, chunks: list[Chunk], **_kwargs) -> str:
        captured["question"] = question
        captured["texts"] = [c.text for c in chunks]
        return "Employees receive paid annual leave [policies.pdf, Page 1]."

    monkeypatch.setattr("app.main.generate_answer", fake_generate_answer)

    client = TestClient(app)
    response = client.post("/ask", json={"question": "What is the leave policy?"})

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "Employees receive paid annual leave [policies.pdf, Page 1]."
    # Top 4 chunks retrieved, deduplicated by (filename, page) preserving order
    assert captured["texts"] == [
        "Leave policy A",
        "Leave policy B",
        "Leave policy C",
        "Leave policy D",
    ]
    assert data["sources"] == [
        {"filename": "policies.pdf", "page": 1},
        {"filename": "policies.pdf", "page": 2},
        {"filename": "policies.pdf", "page": 3},
    ]


def test_ask_returns_fallback_when_no_relevant_chunks(
    test_db_session_factory, monkeypatch: pytest.MonkeyPatch
):
    session_factory, _upload_dir = test_db_session_factory
    with session_factory() as db:
        doc = Document(
            filename="manual.txt",
            content_type="text/plain",
            file_size=100,
            storage_path="/tmp/manual.txt",
            status="indexed",
        )
        db.add(doc)
        db.flush()
        db.add(
            Chunk(
                document_id=doc.id,
                chunk_index=0,
                text="VPN setup instructions",
                page_number=1,
                source_filename="manual.txt",
                embedding=_basis_vector(5),
            )
        )
        db.commit()

    # Orthogonal query vector -> cosine similarity 0.0 < threshold
    monkeypatch.setattr("app.main.embed_query", lambda _q: _basis_vector(10))
    mock_generate = MagicMock()
    monkeypatch.setattr("app.main.generate_answer", mock_generate)

    client = TestClient(app)
    response = client.post("/ask", json={"question": "What is the Q4 stock price?"})

    assert response.status_code == 200
    assert response.json() == {"answer": NO_CONTEXT_MESSAGE, "sources": []}
    mock_generate.assert_not_called()


def test_ask_rejects_blank_question(test_db_session_factory):
    client = TestClient(app)
    response = client.post("/ask", json={"question": "   "})
    assert response.status_code == 400
    assert "blank" in response.json()["detail"].lower()


def test_ask_returns_503_when_groq_api_key_missing(
    test_db_session_factory, monkeypatch: pytest.MonkeyPatch
):
    session_factory, _upload_dir = test_db_session_factory
    with session_factory() as db:
        doc = Document(
            filename="faq.txt",
            content_type="text/plain",
            file_size=50,
            storage_path="/tmp/faq.txt",
            status="indexed",
        )
        db.add(doc)
        db.flush()
        db.add(
            Chunk(
                document_id=doc.id,
                chunk_index=0,
                text="Support hours are 9 to 5.",
                page_number=1,
                source_filename="faq.txt",
                embedding=_basis_vector(0),
            )
        )
        db.commit()

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr("app.main.embed_query", lambda _q: _basis_vector(0))

    client = TestClient(app)
    response = client.post("/ask", json={"question": "What are support hours?"})

    assert response.status_code == 503
    assert "GROQ_API_KEY" in response.json()["detail"]


def test_build_rag_prompt_restricts_to_context():
    chunk = Chunk(
        document_id=1,
        chunk_index=0,
        text="Remote work is allowed on Fridays.",
        page_number=3,
        source_filename="handbook.pdf",
    )
    system_prompt, user_prompt = build_rag_prompt("Can I work remotely?", [chunk])

    assert "ONLY" in system_prompt
    assert "instead of guessing" in system_prompt.lower()
    assert "Enterprise" in system_prompt
    assert "handbook.pdf" in user_prompt
    assert "Page 3" in user_prompt
    assert "Remote work is allowed on Fridays." in user_prompt
    assert "openai/gpt-oss-120b" == DEFAULT_GROQ_MODEL


def test_groq_model_env_override_and_model_not_found_handling(
    test_db_session_factory, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    assert get_groq_model() == "openai/gpt-oss-120b"

    monkeypatch.setenv("GROQ_MODEL", "qwen/qwen3.8-27b")
    assert get_groq_model() == "qwen/qwen3.8-27b"

    with pytest.raises(GroqModelNotFoundError, match="GROQ_MODEL"):
        raise_if_model_not_found(Exception("model_not_found: bad model"), "bad-model")

    session_factory, _upload_dir = test_db_session_factory
    with session_factory() as db:
        doc = Document(
            filename="faq.txt",
            content_type="text/plain",
            file_size=50,
            storage_path="/tmp/faq.txt",
            status="indexed",
        )
        db.add(doc)
        db.flush()
        db.add(
            Chunk(
                document_id=doc.id,
                chunk_index=0,
                text="Support hours are 9 to 5.",
                page_number=1,
                source_filename="faq.txt",
                embedding=_basis_vector(0),
            )
        )
        db.commit()

    def raise_missing_model(*_args, **_kwargs):
        raise GroqModelNotFoundError(
            "Groq model 'bad-model' was not found. Set GROQ_MODEL to an available model."
        )

    monkeypatch.setattr("app.main.embed_query", lambda _q: _basis_vector(0))
    monkeypatch.setattr("app.main.generate_answer", raise_missing_model)

    client = TestClient(app)
    response = client.post("/ask", json={"question": "Support hours?"})
    assert response.status_code == 503
    assert "GROQ_MODEL" in response.json()["detail"]


def test_pgvector_cosine_distance_compiles_for_postgresql():
    distance_expr = Chunk.embedding.cosine_distance(_basis_vector(0))
    stmt = select(Chunk, (1.0 - distance_expr).label("similarity")).order_by(distance_expr.asc()).limit(4)
    compiled = str(stmt.compile(dialect=postgresql.dialect()))
    assert "<=>" in compiled
    assert "LIMIT" in compiled
