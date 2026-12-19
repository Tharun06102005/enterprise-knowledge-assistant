"""Pydantic request and response schemas for the API."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class DocumentResponse(BaseModel):
    """Metadata returned after a document is uploaded and indexed."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    filename: str
    content_type: str
    file_size: int
    status: str
    chunk_count: int = 0
    created_at: datetime


class AskRequest(BaseModel):
    """Question payload for the RAG /ask endpoint."""

    question: str = Field(..., min_length=1, max_length=2000)


class SourceCitation(BaseModel):
    """Source document reference returned alongside an answer."""

    filename: str
    page: int | None = None


class AskResponse(BaseModel):
    """Answer and cited sources returned by POST /ask."""

    answer: str
    sources: list[SourceCitation]


class AgentRequest(BaseModel):
    """Message payload for the tool-calling /agent endpoint."""

    message: str = Field(..., min_length=1, max_length=2000)


class ToolCallLog(BaseModel):
    """Execution record for a single tool invocation made by the agent."""

    tool_name: str
    arguments: dict[str, Any]
    result: dict[str, Any]
    status: str
    error: str | None = None


class AgentResponse(BaseModel):
    """Final answer and tool execution log returned by POST /agent."""

    answer: str
    tool_calls: list[ToolCallLog]
