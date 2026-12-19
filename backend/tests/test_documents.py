"""Tests for document upload endpoint and SQLAlchemy models."""

from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.schema import CreateTable

from app.database import Base, get_db
from app.main import app
from app.models import EMBEDDING_DIMENSION, Chunk, Document


@pytest.fixture()
def test_db_session_factory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide an isolated SQLite database and temporary upload directory per test."""
    db_path = tmp_path / "test.db"
    upload_dir = tmp_path / "uploads"
    monkeypatch.setenv("UPLOAD_DIR", str(upload_dir))

    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False},
    )
    TestingSessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    Base.metadata.create_all(bind=engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    try:
        yield TestingSessionLocal, upload_dir
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_upload_txt_document_saves_metadata_and_file(test_db_session_factory):
    session_factory, upload_dir = test_db_session_factory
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
    assert data["status"] == "uploaded"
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


def test_upload_pdf_document_saves_metadata(test_db_session_factory):
    session_factory, _upload_dir = test_db_session_factory
    client = TestClient(app)

    payload = b"%PDF-1.4\n%fake test pdf content\n"
    response = client.post(
        "/documents",
        files={"file": ("handbook.pdf", payload, "application/pdf")},
    )

    assert response.status_code == 201
    data = response.json()
    assert data["filename"] == "handbook.pdf"
    assert data["content_type"] == "application/pdf"
    assert data["file_size"] == len(payload)

    with session_factory() as db:
        stored = db.get(Document, data["id"])
        assert stored is not None
        assert stored.filename == "handbook.pdf"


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


def test_upload_cleans_up_file_on_database_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    upload_dir = tmp_path / "uploads"
    monkeypatch.setenv("UPLOAD_DIR", str(upload_dir))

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
            status="uploaded",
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
