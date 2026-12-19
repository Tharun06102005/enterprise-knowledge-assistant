"""Tests for the Groq tool-calling AI agent and POST /agent endpoint."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from app.agent import execute_tool, run_agent
from app.main import app
from app.models import EMBEDDING_DIMENSION, Chunk, Document, Ticket


def _basis_vector(index: int) -> list[float]:
    vec = [0.0] * EMBEDDING_DIMENSION
    vec[index] = 1.0
    return vec


def _make_tool_call(call_id: str, name: str, arguments: dict | str):
    raw_args = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=raw_args),
    )


def _make_completion(content: str | None = None, tool_calls: list | None = None):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content, tool_calls=tool_calls or [])
            )
        ]
    )


def _fake_groq_client(responses: list):
    client = MagicMock()
    client.chat.completions.create.side_effect = responses
    return client


def test_agent_uses_search_documents_tool(
    test_db_session_factory, monkeypatch: pytest.MonkeyPatch
):
    session_factory, _upload_dir = test_db_session_factory
    with session_factory() as db:
        doc = Document(
            filename="travel.pdf",
            content_type="application/pdf",
            file_size=200,
            storage_path="/tmp/travel.pdf",
            status="indexed",
        )
        db.add(doc)
        db.flush()
        db.add(
            Chunk(
                document_id=doc.id,
                chunk_index=0,
                text="Meal reimbursement limit is $75 per day.",
                page_number=4,
                source_filename="travel.pdf",
                embedding=_basis_vector(0),
            )
        )
        db.commit()

    monkeypatch.setattr("app.agent.embed_query", lambda _q: _basis_vector(0))
    fake_client = _fake_groq_client(
        [
            _make_completion(
                tool_calls=[
                    _make_tool_call("call_1", "search_documents", {"query": "meal limit"})
                ]
            ),
            _make_completion(content="The meal reimbursement limit is $75 per day (travel.pdf, Page 4)."),
        ]
    )
    monkeypatch.setattr("app.agent.create_groq_client", lambda: fake_client)

    client = TestClient(app)
    response = client.post("/agent", json={"message": "What is the meal limit?"})

    assert response.status_code == 200
    data = response.json()
    assert "$75 per day" in data["answer"]
    assert len(data["tool_calls"]) == 1
    log = data["tool_calls"][0]
    assert log["tool_name"] == "search_documents"
    assert log["status"] == "success"
    assert log["error"] is None
    assert log["result"]["count"] == 1
    assert log["result"]["matches"][0]["filename"] == "travel.pdf"
    assert log["result"]["matches"][0]["page"] == 4

    # Verify tool result was passed back to Groq on second call
    second_call_messages = fake_client.chat.completions.create.call_args_list[1].kwargs["messages"]
    tool_msg = second_call_messages[-1]
    assert tool_msg["role"] == "tool"
    assert tool_msg["tool_call_id"] == "call_1"
    assert "Meal reimbursement limit is $75 per day." in tool_msg["content"]


def test_agent_uses_create_ticket_tool_and_persists_ticket(
    test_db_session_factory, monkeypatch: pytest.MonkeyPatch
):
    session_factory, _upload_dir = test_db_session_factory
    fake_client = _fake_groq_client(
        [
            _make_completion(
                tool_calls=[
                    _make_tool_call(
                        "call_2",
                        "create_ticket",
                        {
                            "title": "VPN access issue",
                            "description": "Cannot connect to corporate VPN from home.",
                            "priority": "high",
                        },
                    )
                ]
            ),
            _make_completion(content="I created high-priority support ticket #1 for your VPN issue."),
        ]
    )
    monkeypatch.setattr("app.agent.create_groq_client", lambda: fake_client)

    client = TestClient(app)
    response = client.post(
        "/agent",
        json={"message": "Open a high priority ticket because my VPN isn't working."},
    )

    assert response.status_code == 200
    data = response.json()
    assert "ticket #1" in data["answer"].lower()
    assert len(data["tool_calls"]) == 1
    log = data["tool_calls"][0]
    assert log["tool_name"] == "create_ticket"
    assert log["status"] == "success"
    assert log["result"]["priority"] == "high"
    assert log["result"]["status"] == "open"

    with session_factory() as db:
        tickets = db.scalars(select(Ticket)).all()
        assert len(tickets) == 1
        assert tickets[0].id == log["result"]["ticket_id"]
        assert tickets[0].title == "VPN access issue"
        assert tickets[0].priority == "high"
        assert tickets[0].status == "open"


def test_agent_uses_draft_email_tool_without_sending(
    test_db_session_factory, monkeypatch: pytest.MonkeyPatch
):
    fake_client = _fake_groq_client(
        [
            _make_completion(
                tool_calls=[
                    _make_tool_call(
                        "call_3",
                        "draft_email",
                        {
                            "to": "it-support@company.com",
                            "subject": "Laptop replacement request",
                            "body": "Hi IT team, please help arrange a replacement laptop.",
                        },
                    )
                ]
            ),
            _make_completion(content="Here is your drafted email (not sent)."),
        ]
    )
    monkeypatch.setattr("app.agent.create_groq_client", lambda: fake_client)

    client = TestClient(app)
    response = client.post(
        "/agent",
        json={"message": "Draft an email to it-support@company.com requesting a laptop replacement."},
    )

    assert response.status_code == 200
    data = response.json()
    assert "drafted" in data["answer"].lower()
    assert len(data["tool_calls"]) == 1
    log = data["tool_calls"][0]
    assert log["tool_name"] == "draft_email"
    assert log["status"] == "success"
    assert log["result"]["drafted"] is True
    assert log["result"]["sent"] is False
    assert log["result"]["to"] == "it-support@company.com"


def test_agent_handles_failed_tool_calls_gracefully(
    test_db_session_factory, monkeypatch: pytest.MonkeyPatch
):
    fake_client = _fake_groq_client(
        [
            _make_completion(
                tool_calls=[
                    _make_tool_call("bad_json", "draft_email", "{not valid json"),
                    _make_tool_call(
                        "bad_email",
                        "draft_email",
                        {"to": "not-an-email", "subject": "Hi", "body": "Test"},
                    ),
                    _make_tool_call(
                        "bad_priority",
                        "create_ticket",
                        {"title": "Bug", "description": "Broken", "priority": "critical"},
                    ),
                    _make_tool_call("unknown", "delete_database", {}),
                ]
            ),
            _make_completion(content="I encountered errors running those tools and could not complete them."),
        ]
    )
    monkeypatch.setattr("app.agent.create_groq_client", lambda: fake_client)

    client = TestClient(app)
    response = client.post("/agent", json={"message": "Do invalid actions."})

    assert response.status_code == 200
    data = response.json()
    assert len(data["tool_calls"]) == 4
    assert all(tc["status"] == "error" for tc in data["tool_calls"])
    assert "Invalid tool arguments" in data["tool_calls"][0]["error"]
    assert "Invalid recipient email address" in data["tool_calls"][1]["error"]
    assert "Invalid priority" in data["tool_calls"][2]["error"]
    assert "Unknown tool" in data["tool_calls"][3]["error"]


def test_execute_tool_rolls_back_on_database_error():
    mock_db = MagicMock()
    mock_db.commit.side_effect = SQLAlchemyError("DB down")

    entry = execute_tool(
        "create_ticket",
        json.dumps({"title": "Outage", "description": "Service unreachable", "priority": "urgent"}),
        mock_db,
    )

    assert entry["status"] == "error"
    assert "Database error" in entry["error"]
    mock_db.rollback.assert_called_once()


def test_agent_responds_without_tool_calls(
    test_db_session_factory, monkeypatch: pytest.MonkeyPatch
):
    fake_client = _fake_groq_client(
        [_make_completion(content="Hello! I can search docs, create tickets, or draft emails.")]
    )
    monkeypatch.setattr("app.agent.create_groq_client", lambda: fake_client)

    client = TestClient(app)
    response = client.post("/agent", json={"message": "What can you do?"})

    assert response.status_code == 200
    assert response.json()["tool_calls"] == []
    assert "search docs" in response.json()["answer"].lower()


def test_agent_stops_at_max_iterations(test_db_session_factory):
    session_factory, _upload_dir = test_db_session_factory
    looping_client = _fake_groq_client(
        [
            _make_completion(
                tool_calls=[
                    _make_tool_call(
                        "loop_1",
                        "draft_email",
                        {"to": "a@b.com", "subject": "Hi", "body": "Body"},
                    )
                ]
            ),
            _make_completion(
                tool_calls=[
                    _make_tool_call(
                        "loop_2",
                        "draft_email",
                        {"to": "a@b.com", "subject": "Hi", "body": "Body"},
                    )
                ]
            ),
        ]
    )

    with session_factory() as db:
        result = run_agent("Loop forever", db, client=looping_client, max_iterations=2)

    assert len(result["tool_calls"]) == 2
    assert "maximum number of tool-calling steps" in result["answer"].lower()


def test_agent_rejects_blank_message(test_db_session_factory):
    client = TestClient(app)
    response = client.post("/agent", json={"message": "   "})
    assert response.status_code == 400
    assert "blank" in response.json()["detail"].lower()


def test_agent_returns_503_when_groq_api_key_missing(
    test_db_session_factory, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    client = TestClient(app)
    response = client.post("/agent", json={"message": "Help me"})
    assert response.status_code == 503
    assert "GROQ_API_KEY" in response.json()["detail"]


def test_agent_returns_clear_error_when_model_not_found(
    test_db_session_factory, monkeypatch: pytest.MonkeyPatch
):
    from groq import NotFoundError
    import httpx

    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp = httpx.Response(404, request=req)
    missing_err = NotFoundError("model_not_found", response=resp, body=None)

    fake_client = MagicMock()
    fake_client.chat.completions.create.side_effect = missing_err
    monkeypatch.setenv("GROQ_MODEL", "deprecated-model")
    monkeypatch.setattr("app.agent.create_groq_client", lambda: fake_client)

    client = TestClient(app)
    response = client.post("/agent", json={"message": "Search docs"})
    assert response.status_code == 503
    detail = response.json()["detail"]
    assert "deprecated-model" in detail
    assert "GROQ_MODEL" in detail
