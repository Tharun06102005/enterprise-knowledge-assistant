"""Pydantic request and response schemas for the API."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

AssistantTone = Literal["professional", "concise", "friendly", "technical"]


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


class SettingsUpdate(BaseModel):
    """Request payload for updating assistant settings."""

    company_name: str = Field(..., min_length=1, max_length=120)
    assistant_tone: AssistantTone
    top_k: int = Field(..., ge=1, le=20)


class SettingsResponse(BaseModel):
    """Persisted assistant configuration returned by /settings."""

    model_config = ConfigDict(from_attributes=True)

    company_name: str
    assistant_tone: AssistantTone
    top_k: int
    updated_at: datetime
