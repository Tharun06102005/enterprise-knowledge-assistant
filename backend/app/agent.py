"""Groq tool-calling AI agent with document search, ticketing, and email drafting tools."""

import json
import logging
import os
import re
from typing import Any

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.models import Ticket
from app.rag import (
    DEFAULT_TOP_K,
    embed_query,
    get_groq_model,
    raise_if_model_not_found,
    retrieve_relevant_chunks,
)
from app.settings_service import (
    DEFAULT_ASSISTANT_TONE,
    DEFAULT_COMPANY_NAME,
    get_tone_instruction,
)

logger = logging.getLogger(__name__)

MAX_AGENT_ITERATIONS = 5
ALLOWED_PRIORITIES = {"low", "medium", "high", "urgent"}
EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

AGENT_SYSTEM_PROMPT = (
    "You are an enterprise knowledge assistant agent with access to tools:\n"
    "1. search_documents: search uploaded company documents for factual information.\n"
    "2. create_ticket: create a support ticket in the database.\n"
    "3. draft_email: draft an email without sending it.\n\n"
    "Decide which tool(s) to use based on the user's request. "
    "When answering factual questions, use search_documents and base your answer ONLY "
    "on the returned results (cite filename and page). If no relevant documents are found, "
    "state that clearly instead of guessing. "
    "When creating a ticket, confirm the ticket ID, priority, and status. "
    "When drafting an email, clearly note that it is only a draft and has not been sent. "
    "If a tool call fails, explain the failure honestly."
)

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": "Search uploaded PDF and text documents using semantic similarity.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query describing what information to find.",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_ticket",
            "description": "Create and persist a support ticket in the tickets table.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "Concise title summarizing the support ticket.",
                    },
                    "description": {
                        "type": "string",
                        "description": "Detailed description of the issue or request.",
                    },
                    "priority": {
                        "type": "string",
                        "enum": ["low", "medium", "high", "urgent"],
                        "description": "Ticket priority level (defaults to 'medium').",
                    },
                },
                "required": ["title", "description"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "draft_email",
            "description": "Draft an email without sending it.",
            "parameters": {
                "type": "object",
                "properties": {
                    "to": {
                        "type": "string",
                        "description": "Recipient email address.",
                    },
                    "subject": {
                        "type": "string",
                        "description": "Email subject line.",
                    },
                    "body": {
                        "type": "string",
                        "description": "Body content of the email.",
                    },
                },
                "required": ["to", "subject", "body"],
            },
        },
    },
]


def _require_non_empty_str(value: Any, field_name: str, max_length: int | None = None) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"'{field_name}' must be a non-empty string.")
    cleaned = value.strip()
    if max_length is not None and len(cleaned) > max_length:
        raise ValueError(f"'{field_name}' must be at most {max_length} characters.")
    return cleaned


def build_agent_system_prompt(
    company_name: str = DEFAULT_COMPANY_NAME,
    assistant_tone: str = DEFAULT_ASSISTANT_TONE,
) -> str:
    """Build the agent system prompt incorporating configured company name and tone."""
    tone_instruction = get_tone_instruction(assistant_tone)
    return (
        f"You are the {company_name} knowledge assistant agent with access to tools:\n"
        "1. search_documents: search uploaded company documents for factual information.\n"
        "2. create_ticket: create a support ticket in the database.\n"
        "3. draft_email: draft an email without sending it.\n\n"
        f"{tone_instruction} "
        "Decide which tool(s) to use based on the user's request. "
        "When answering factual questions, use search_documents and base your answer ONLY "
        "on the returned results (cite filename and page). If no relevant documents are found, "
        "state that clearly instead of guessing. "
        "When creating a ticket, confirm the ticket ID, priority, and status. "
        "When drafting an email, clearly note that it is only a draft and has not been sent. "
        "If a tool call fails, explain the failure honestly."
    )


def tool_search_documents(db: Session, query: Any, top_k: int = DEFAULT_TOP_K) -> dict[str, Any]:
    """Run RAG semantic retrieval over uploaded document chunks."""
    clean_query = _require_non_empty_str(query, "query", max_length=2000)
    query_embedding = embed_query(clean_query)
    results = retrieve_relevant_chunks(db, query_embedding, top_k=top_k)
    matches = [
        {
            "text": chunk.text,
            "filename": chunk.source_filename,
            "page": chunk.page_number,
            "similarity": round(score, 4),
        }
        for chunk, score in results
    ]
    return {"matches": matches, "count": len(matches)}


def tool_create_ticket(
    db: Session,
    title: Any,
    description: Any,
    priority: Any = "medium",
) -> dict[str, Any]:
    """Validate and save a support ticket to the tickets table."""
    clean_title = _require_non_empty_str(title, "title", max_length=255)
    clean_description = _require_non_empty_str(description, "description", max_length=5000)

    if not isinstance(priority, str):
        raise ValueError("'priority' must be a string.")
    clean_priority = priority.strip().lower()
    if clean_priority not in ALLOWED_PRIORITIES:
        raise ValueError(
            f"Invalid priority '{priority}'. Must be one of: {', '.join(sorted(ALLOWED_PRIORITIES))}."
        )

    ticket = Ticket(
        title=clean_title,
        description=clean_description,
        priority=clean_priority,
        status="open",
    )
    try:
        db.add(ticket)
        db.commit()
        db.refresh(ticket)
    except SQLAlchemyError:
        db.rollback()
        raise

    return {
        "ticket_id": ticket.id,
        "title": ticket.title,
        "description": ticket.description,
        "priority": ticket.priority,
        "status": ticket.status,
    }


def tool_draft_email(to: Any, subject: Any, body: Any) -> dict[str, Any]:
    """Validate inputs and return a drafted email payload without sending it."""
    clean_to = _require_non_empty_str(to, "to", max_length=255)
    if not EMAIL_PATTERN.match(clean_to):
        raise ValueError(f"Invalid recipient email address: '{clean_to}'.")
    clean_subject = _require_non_empty_str(subject, "subject", max_length=255)
    clean_body = _require_non_empty_str(body, "body", max_length=10000)

    return {
        "drafted": True,
        "sent": False,
        "to": clean_to,
        "subject": clean_subject,
        "body": clean_body,
    }


def execute_tool(
    name: str,
    raw_arguments: str | None,
    db: Session,
    top_k: int = DEFAULT_TOP_K,
) -> dict[str, Any]:
    """Parse arguments, execute a named tool safely, and return a structured log entry."""
    arguments: dict[str, Any] = {}
    try:
        parsed = json.loads(raw_arguments or "{}")
        if not isinstance(parsed, dict):
            raise ValueError("Tool arguments must be a JSON object.")
        arguments = parsed
    except (json.JSONDecodeError, ValueError) as exc:
        logger.warning("Invalid JSON arguments for tool %r: %s", name, exc)
        return {
            "tool_name": name,
            "arguments": {},
            "result": {"error": f"Invalid tool arguments: {exc}"},
            "status": "error",
            "error": f"Invalid tool arguments: {exc}",
        }

    try:
        if name == "search_documents":
            result = tool_search_documents(db, query=arguments.get("query"), top_k=top_k)
        elif name == "create_ticket":
            result = tool_create_ticket(
                db,
                title=arguments.get("title"),
                description=arguments.get("description"),
                priority=arguments.get("priority", "medium"),
            )
        elif name == "draft_email":
            result = tool_draft_email(
                to=arguments.get("to"),
                subject=arguments.get("subject"),
                body=arguments.get("body"),
            )
        else:
            raise ValueError(f"Unknown tool: '{name}'.")
    except ValueError as exc:
        logger.warning("Tool %r validation/dispatch error: %s", name, exc)
        return {
            "tool_name": name,
            "arguments": arguments,
            "result": {"error": str(exc)},
            "status": "error",
            "error": str(exc),
        }
    except SQLAlchemyError as exc:
        logger.exception("Database error while executing tool %r", name)
        return {
            "tool_name": name,
            "arguments": arguments,
            "result": {"error": f"Database error in tool '{name}'."},
            "status": "error",
            "error": f"Database error in tool '{name}': {exc.__class__.__name__}",
        }
    except Exception as exc:
        logger.exception("Unexpected error while executing tool %r", name)
        return {
            "tool_name": name,
            "arguments": arguments,
            "result": {"error": f"Tool '{name}' failed unexpectedly."},
            "status": "error",
            "error": str(exc),
        }

    logger.info("Executed tool %r successfully.", name)
    return {
        "tool_name": name,
        "arguments": arguments,
        "result": result,
        "status": "success",
        "error": None,
    }


def create_groq_client() -> Any:
    """Instantiate a Groq SDK client using GROQ_API_KEY."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not configured.")

    from groq import Groq

    return Groq(api_key=api_key)


def run_agent(
    message: str,
    db: Session,
    client: Any | None = None,
    max_iterations: int = MAX_AGENT_ITERATIONS,
    company_name: str = DEFAULT_COMPANY_NAME,
    assistant_tone: str = DEFAULT_ASSISTANT_TONE,
    top_k: int = DEFAULT_TOP_K,
) -> dict[str, Any]:
    """Run the Groq tool-calling loop and return the final answer plus tool call logs."""
    groq_client = client if client is not None else create_groq_client()
    model_name = get_groq_model()

    system_prompt = build_agent_system_prompt(
        company_name=company_name,
        assistant_tone=assistant_tone,
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": message},
    ]
    tool_call_logs: list[dict[str, Any]] = []

    for iteration in range(1, max_iterations + 1):
        logger.info("Agent iteration %d/%d using model=%s", iteration, max_iterations, model_name)
        try:
            completion = groq_client.chat.completions.create(
                model=model_name,
                messages=messages,
                tools=TOOL_DEFINITIONS,
                tool_choice="auto",
                temperature=0.0,
            )
        except Exception as exc:
            raise_if_model_not_found(exc, model_name)
            raise
        assistant_msg = completion.choices[0].message
        requested_calls = getattr(assistant_msg, "tool_calls", None) or []

        if not requested_calls:
            final_answer = (getattr(assistant_msg, "content", None) or "").strip()
            if not final_answer:
                raise ValueError("Groq returned an empty agent response.")
            return {"answer": final_answer, "tool_calls": tool_call_logs}

        messages.append(
            {
                "role": "assistant",
                "content": getattr(assistant_msg, "content", None) or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in requested_calls
                ],
            }
        )

        for tc in requested_calls:
            log_entry = execute_tool(tc.function.name, tc.function.arguments, db, top_k=top_k)
            tool_call_logs.append(log_entry)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(log_entry["result"]),
                }
            )

    logger.warning("Agent reached max iterations (%d) without a final response.", max_iterations)
    return {
        "answer": (
            "I reached the maximum number of tool-calling steps before completing "
            "the request. Please review the tool call log or rephrase your request."
        ),
        "tool_calls": tool_call_logs,
    }
