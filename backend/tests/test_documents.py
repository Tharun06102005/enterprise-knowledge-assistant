"""Tests for document upload endpoint and SQLAlchemy models."""

from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import select
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.schema import CreateTable

from app.database import get_db
from app.main import app
from app.models import EMBEDDING_DIMENSION, Chunk, Document
from tests.conftest import make_pdf_bytes


def _fake_embeddings(texts: list[str]) -> list[list[float]]:
    return [[0.05] * EMBEDDING_DIMENSION for _ in texts]


def test_upload_txt_document_saves_metadata_chunks_and_file(
    test_db_session_factory, monkeypatch: pytest.MonkeyPatch
):
    session_factory, upload_dir = test_db_session_factory
    monkeypatch.setattr("app.main.embed_texts", _fake_embeddings)
    client = TestClient(app)

    payload = b"Internal onboarding guide content."
    response = client.post(
        "/documents",
        files={"file": ("onboarding.txt", payload, "text/plain")},
    )

    assert response.status_code == 201
    data = response.json()
    assert data["filename"] == "onboarding.txt"
    assert data["content_type"] == "text/plain"
    assert data["file_size"] == len(payload)
    assert data["status"] == "indexed"
    assert data["chunk_count"] == 1
    assert "id" in data
    assert "created_at" in data

    with session_factory() as db:
        docs = db.scalars(select(Document)).all()
        assert len(docs) == 1
        assert docs[0].filename == "onboarding.txt"
        assert docs[0].file_size == len(payload)
        stored_path = Path(docs[0].storage_path)
        assert stored_path.exists()
        assert stored_path.parent == upload_dir
        assert stored_path.read_bytes() == payload

        chunks = db.scalars(select(Chunk)).all()
        assert len(chunks) == 1
        assert chunks[0].text == "Internal onboarding guide content."
        assert chunks[0].page_number == 1
        assert chunks[0].source_filename == "onboarding.txt"
        assert len(chunks[0].embedding) == EMBEDDING_DIMENSION


def test_upload_pdf_document_saves_metadata_and_page_chunks(
    test_db_session_factory, monkeypatch: pytest.MonkeyPatch
):
    session_factory, _upload_dir = test_db_session_factory
    monkeypatch.setattr("app.main.embed_texts", _fake_embeddings)
    client = TestClient(app)

    payload = make_pdf_bytes(["Handbook page one content.", "Handbook page two content."])
    response = client.post(
        "/documents",
        files={"file": ("handbook.pdf", payload, "application/pdf")},
    )

    assert response.status_code == 201
    data = response.json()
    assert data["filename"] == "handbook.pdf"
    assert data["content_type"] == "application/pdf"
    assert data["file_size"] == len(payload)
    assert data["chunk_count"] == 2

    with session_factory() as db:
        stored = db.get(Document, data["id"])
        assert stored is not None
        assert stored.filename == "handbook.pdf"
        chunks = db.scalars(select(Chunk).order_by(Chunk.page_number)).all()
        assert [(c.page_number, c.source_filename) for c in chunks] == [
            (1, "handbook.pdf"),
            (2, "handbook.pdf"),
        ]


def test_upload_rejects_unsupported_file_type(test_db_session_factory):
    session_factory, upload_dir = test_db_session_factory
    client = TestClient(app)

    response = client.post(
        "/documents",
        files={"file": ("script.py", b"print('hi')", "text/x-python")},
    )

    assert response.status_code == 400
    assert "Only PDF (.pdf) and text (.txt)" in response.json()["detail"]

    with session_factory() as db:
        assert db.scalars(select(Document)).all() == []
    assert not upload_dir.exists() or list(upload_dir.iterdir()) == []


def test_upload_rejects_empty_file(test_db_session_factory):
    session_factory, _upload_dir = test_db_session_factory
    client = TestClient(app)

    response = client.post(
        "/documents",
        files={"file": ("empty.txt", b"", "text/plain")},
    )

    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()

    with session_factory() as db:
        assert db.scalars(select(Document)).all() == []


def test_upload_cleans_up_file_on_database_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    upload_dir = tmp_path / "uploads"
    monkeypatch.setenv("UPLOAD_DIR", str(upload_dir))
    monkeypatch.setattr("app.main.embed_texts", _fake_embeddings)

    mock_session = MagicMock()
    mock_session.commit.side_effect = SQLAlchemyError("DB write failed")

    def override_get_db():
        yield mock_session

    app.dependency_overrides[get_db] = override_get_db
    try:
        client = TestClient(app)
        response = client.post(
            "/documents",
            files={"file": ("notes.txt", b"Some text", "text/plain")},
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 500
    assert response.json()["detail"] == "Failed to save document metadata."
    mock_session.rollback.assert_called_once()
    assert not upload_dir.exists() or list(upload_dir.iterdir()) == []


def test_chunk_model_pgvector_embedding_dimension_for_minilm(test_db_session_factory):
    session_factory, _upload_dir = test_db_session_factory

    assert EMBEDDING_DIMENSION == 384

    ddl = str(CreateTable(Chunk.__table__).compile(dialect=postgresql.dialect()))
    assert "vector(384)" in ddl.lower()

    with session_factory() as db:
        doc = Document(
            filename="policy.pdf",
            content_type="application/pdf",
            file_size=123,
            storage_path="/tmp/policy.pdf",
            status="indexed",
        )
        db.add(doc)
        db.commit()
        db.refresh(doc)

        chunk = Chunk(
            document_id=doc.id,
            chunk_index=0,
            text="Annual leave policy details.",
            page_number=2,
            source_filename="policy.pdf",
            embedding=[0.01] * EMBEDDING_DIMENSION,
        )
        db.add(chunk)
        db.commit()
        db.refresh(chunk)

        assert chunk.text == "Annual leave policy details."
        assert chunk.page_number == 2
        assert chunk.source_filename == "policy.pdf"
        assert chunk.embedding is not None
        assert len(chunk.embedding) == 384
