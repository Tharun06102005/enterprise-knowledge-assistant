"""Tests for /settings API, GET /documents, and settings propagation into prompts."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import pytest

from app.main import app
from app.models import EMBEDDING_DIMENSION, Chunk, Document
from app.rag import build_rag_prompt


def _basis_vector(index: int) -> list[float]:
    vec = [0.0] * EMBEDDING_DIMENSION
    vec[index] = 1.0
    return vec


def test_get_settings_returns_defaults(test_db_session_factory):
    client = TestClient(app)
    response = client.get("/settings")

    assert response.status_code == 200
    data = response.json()
    assert data["company_name"] == "Enterprise"
    assert data["assistant_tone"] == "professional"
    assert data["top_k"] == 4
    assert "updated_at" in data


def test_update_settings_persists_and_validates(test_db_session_factory):
    client = TestClient(app)

    update_resp = client.put(
        "/settings",
        json={
            "company_name": "Acme Corp",
            "assistant_tone": "concise",
            "top_k": 2,
        },
    )
    assert update_resp.status_code == 200
    assert update_resp.json()["company_name"] == "Acme Corp"
    assert update_resp.json()["assistant_tone"] == "concise"
    assert update_resp.json()["top_k"] == 2

    read_resp = client.get("/settings")
    assert read_resp.status_code == 200
    assert read_resp.json()["company_name"] == "Acme Corp"
    assert read_resp.json()["top_k"] == 2

    # Invalid tone
    assert (
        client.put(
            "/settings",
            json={"company_name": "Acme", "assistant_tone": "sarcastic", "top_k": 4},
        ).status_code
        == 422
    )
    # Invalid top_k
    assert (
        client.put(
            "/settings",
            json={"company_name": "Acme", "assistant_tone": "concise", "top_k": 0},
        ).status_code
        == 422
    )
    # Blank company name
    assert (
        client.put(
            "/settings",
            json={"company_name": "   ", "assistant_tone": "concise", "top_k": 4},
        ).status_code
        == 400
    )


def test_list_documents_returns_chunk_counts(test_db_session_factory):
    session_factory, _upload_dir = test_db_session_factory
    with session_factory() as db:
        doc1 = Document(
            filename="alpha.txt",
            content_type="text/plain",
            file_size=120,
            storage_path="/tmp/alpha.txt",
            status="indexed",
        )
        doc2 = Document(
            filename="beta.pdf",
            content_type="application/pdf",
            file_size=480,
            storage_path="/tmp/beta.pdf",
            status="indexed",
        )
        db.add_all([doc1, doc2])
        db.flush()
        db.add_all(
            [
                Chunk(
                    document_id=doc2.id,
                    chunk_index=0,
                    text="Chunk 1",
                    page_number=1,
                    source_filename="beta.pdf",
                    embedding=_basis_vector(0),
                ),
                Chunk(
                    document_id=doc2.id,
                    chunk_index=1,
                    text="Chunk 2",
                    page_number=2,
                    source_filename="beta.pdf",
                    embedding=_basis_vector(0),
                ),
            ]
        )
        db.commit()

    client = TestClient(app)
    response = client.get("/documents")
    assert response.status_code == 200
    items = response.json()
    assert len(items) == 2
    by_name = {item["filename"]: item for item in items}
    assert by_name["alpha.txt"]["chunk_count"] == 0
    assert by_name["beta.pdf"]["chunk_count"] == 2


def test_settings_applied_to_ask_prompt_and_top_k(
    test_db_session_factory, monkeypatch: pytest.MonkeyPatch
):
    session_factory, _upload_dir = test_db_session_factory
    with session_factory() as db:
        doc = Document(
            filename="guide.pdf",
            content_type="application/pdf",
            file_size=300,
            storage_path="/tmp/guide.pdf",
            status="indexed",
        )
        db.add(doc)
        db.flush()
        for i in range(4):
            db.add(
                Chunk(
                    document_id=doc.id,
                    chunk_index=i,
                    text=f"Policy section {i}",
                    page_number=i + 1,
                    source_filename="guide.pdf",
                    embedding=[0.99 - i * 0.05, 0.1 + i * 0.05]
                    + [0.0] * (EMBEDDING_DIMENSION - 2),
                )
            )
        db.commit()

    client = TestClient(app)
    client.put(
        "/settings",
        json={"company_name": "Northwind", "assistant_tone": "technical", "top_k": 2},
    )

    monkeypatch.setattr("app.main.embed_query", lambda _q: _basis_vector(0))
    captured: dict = {}

    def fake_generate(question, chunks, company_name, assistant_tone):
        captured["company_name"] = company_name
        captured["assistant_tone"] = assistant_tone
        captured["chunk_count"] = len(chunks)
        return "Technical answer."

    monkeypatch.setattr("app.main.generate_answer", fake_generate)

    resp = client.post("/ask", json={"question": "Describe policy?"})
    assert resp.status_code == 200
    assert captured == {
        "company_name": "Northwind",
        "assistant_tone": "technical",
        "chunk_count": 2,
    }

    system_prompt, _ = build_rag_prompt(
        "Describe policy?",
        [
            Chunk(
                document_id=1,
                chunk_index=0,
                text="Details",
                page_number=1,
                source_filename="guide.pdf",
            )
        ],
        company_name="Northwind",
        assistant_tone="technical",
    )
    assert "Northwind" in system_prompt
    assert "technical" in system_prompt.lower()


def test_settings_applied_to_agent_prompt(
    test_db_session_factory, monkeypatch: pytest.MonkeyPatch
):
    client = TestClient(app)
    client.put(
        "/settings",
        json={"company_name": "Globex", "assistant_tone": "friendly", "top_k": 3},
    )

    fake_client = MagicMock()
    fake_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="Happy to help!", tool_calls=[])
            )
        ]
    )
    monkeypatch.setattr("app.agent.create_groq_client", lambda: fake_client)

    resp = client.post("/agent", json={"message": "Hi!"})
    assert resp.status_code == 200

    system_msg = fake_client.chat.completions.create.call_args.kwargs["messages"][0]
    assert system_msg["role"] == "system"
    assert "Globex" in system_msg["content"]
    assert "warm" in system_msg["content"].lower()
