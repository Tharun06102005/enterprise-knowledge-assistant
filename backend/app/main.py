"""FastAPI application entrypoint for the Enterprise Knowledge Assistant."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
from uuid import uuid4

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pypdf.errors import PdfReadError
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.agent import run_agent
from app.database import get_db, init_db
from app.models import Chunk, Document
from app.rag import (
    DEFAULT_TOP_K,
    NO_CONTEXT_MESSAGE,
    embed_query,
    embed_texts,
    extract_and_chunk_document,
    extract_sources,
    generate_answer,
    retrieve_relevant_chunks,
)
from app.schemas import (
    AgentRequest,
    AgentResponse,
    AskRequest,
    AskResponse,
    DocumentResponse,
    SourceCitation,
    ToolCallLog,
)

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS: dict[str, set[str]] = {
    ".pdf": {"application/pdf", "application/octet-stream"},
    ".txt": {"text/plain", "application/octet-stream"},
}
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
DEFAULT_UPLOAD_DIR = Path(__file__).resolve().parents[1] / "uploads"


def get_upload_dir() -> Path:
    """Return the configured directory used to store uploaded files."""
    return Path(os.getenv("UPLOAD_DIR", str(DEFAULT_UPLOAD_DIR)))


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Initialize database tables on application startup."""
    logger.info("Initializing database schema.")
    try:
        init_db()
    except SQLAlchemyError:
        logger.exception("Failed to initialize database schema on startup.")
        raise
    yield


app = FastAPI(
    title="Enterprise Knowledge Assistant API",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, _exc: Exception) -> JSONResponse:
    """Log unhandled errors and return a generic 500 JSON response."""
    logger.exception("Unhandled error while processing %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Internal server error."},
    )


@app.get("/health", tags=["health"])
async def health_check() -> dict[str, str]:
    """Return service health status."""
    return {"status": "ok"}


@app.post(
    "/documents",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["documents"],
)
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> DocumentResponse:
    """Accept a PDF or .txt upload, extract/chunk/embed its text, and persist to DB."""
    if not file.filename:
        logger.warning("Rejected upload with missing filename.")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Filename is required.",
        )

    sanitized_name = Path(file.filename).name
    extension = Path(sanitized_name).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        logger.warning("Rejected unsupported file extension: %s", sanitized_name)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF (.pdf) and text (.txt) files are supported.",
        )

    normalized_content_type = (file.content_type or "application/octet-stream").split(";")[0].strip().lower()
    if normalized_content_type not in ALLOWED_EXTENSIONS[extension]:
        logger.warning(
            "Rejected mismatched content type %r for file %s",
            normalized_content_type,
            sanitized_name,
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported content type '{normalized_content_type}' for {extension} file.",
        )

    contents = await file.read(MAX_FILE_SIZE_BYTES + 1)
    file_size = len(contents)

    if file_size == 0:
        logger.warning("Rejected empty file upload: %s", sanitized_name)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    if file_size > MAX_FILE_SIZE_BYTES:
        logger.warning("Rejected oversized file %s (%d bytes)", sanitized_name, file_size)
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB.",
        )

    upload_dir = get_upload_dir()
    saved_path = upload_dir / f"{uuid4().hex}{extension}"
    try:
        upload_dir.mkdir(parents=True, exist_ok=True)
        saved_path.write_bytes(contents)
    except OSError as exc:
        logger.exception("Failed to write uploaded file %s to disk", sanitized_name)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to store uploaded file.",
        ) from exc

    try:
        chunk_records = extract_and_chunk_document(saved_path, sanitized_name, extension)
    except (PdfReadError, ValueError, OSError) as exc:
        saved_path.unlink(missing_ok=True)
        logger.warning("Failed to extract text from %s: %s", sanitized_name, exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Failed to extract text from the uploaded file.",
        ) from exc

    if not chunk_records:
        saved_path.unlink(missing_ok=True)
        logger.warning("No extractable text found in %s", sanitized_name)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No extractable text found in the uploaded file.",
        )

    try:
        embeddings = embed_texts([record["text"] for record in chunk_records])
    except Exception as exc:
        saved_path.unlink(missing_ok=True)
        logger.exception("Failed to generate embeddings for %s", sanitized_name)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to generate document embeddings.",
        ) from exc

    document = Document(
        filename=sanitized_name,
        content_type=normalized_content_type,
        file_size=file_size,
        storage_path=str(saved_path),
        status="indexed",
    )

    try:
        db.add(document)
        db.flush()

        chunk_models = [
            Chunk(
                document_id=document.id,
                chunk_index=record["chunk_index"],
                text=record["text"],
                page_number=record["page_number"],
                source_filename=record["source_filename"],
                embedding=embedding,
            )
            for record, embedding in zip(chunk_records, embeddings)
        ]
        db.add_all(chunk_models)
        db.commit()
        db.refresh(document)
    except SQLAlchemyError as exc:
        db.rollback()
        if saved_path.exists():
            saved_path.unlink(missing_ok=True)
        logger.exception("Database error while saving document and chunks for %s", sanitized_name)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save document metadata.",
        ) from exc

    logger.info(
        "Indexed document id=%s filename=%r content_type=%s size=%d chunks=%d",
        document.id,
        document.filename,
        document.content_type,
        document.file_size,
        len(chunk_models),
    )
    return DocumentResponse(
        id=document.id,
        filename=document.filename,
        content_type=document.content_type,
        file_size=document.file_size,
        status=document.status,
        chunk_count=len(chunk_models),
        created_at=document.created_at,
    )


@app.post(
    "/ask",
    response_model=AskResponse,
    tags=["qa"],
)
def ask_question(
    payload: AskRequest,
    db: Session = Depends(get_db),
) -> AskResponse:
    """Embed a question, retrieve top 4 relevant chunks, and answer via Groq."""
    question = payload.question.strip()
    if not question:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question must not be blank.",
        )

    try:
        query_embedding = embed_query(question)
    except Exception as exc:
        logger.exception("Failed to embed user question.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to embed question.",
        ) from exc

    try:
        results = retrieve_relevant_chunks(db, query_embedding, top_k=DEFAULT_TOP_K)
    except SQLAlchemyError as exc:
        logger.exception("Database error during similarity search.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve relevant document chunks.",
        ) from exc

    if not results:
        logger.info("No relevant chunks found for question (length=%d).", len(question))
        return AskResponse(answer=NO_CONTEXT_MESSAGE, sources=[])

    retrieved_chunks = [chunk for chunk, _score in results]
    try:
        answer = generate_answer(question, retrieved_chunks)
    except RuntimeError as exc:
        logger.error("LLM configuration error: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("Failed to generate answer from Groq.")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to generate answer from LLM.",
        ) from exc

    sources = [SourceCitation(**source) for source in extract_sources(retrieved_chunks)]
    logger.info(
        "Answered question (length=%d) using %d chunk(s) across %d source(s).",
        len(question),
        len(retrieved_chunks),
        len(sources),
    )
    return AskResponse(answer=answer, sources=sources)


@app.post(
    "/agent",
    response_model=AgentResponse,
    tags=["agent"],
)
def run_agent_endpoint(
    payload: AgentRequest,
    db: Session = Depends(get_db),
) -> AgentResponse:
    """Run the Groq tool-calling agent and return the final answer and tool call log."""
    message = payload.message.strip()
    if not message:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Message must not be blank.",
        )

    try:
        result = run_agent(message, db)
    except RuntimeError as exc:
        logger.error("Agent configuration error: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("Failed to run agent with Groq.")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to run agent with LLM.",
        ) from exc

    tool_calls = [ToolCallLog(**entry) for entry in result["tool_calls"]]
    logger.info(
        "Agent completed request (length=%d) with %d tool call(s).",
        len(message),
        len(tool_calls),
    )
    return AgentResponse(answer=result["answer"], tool_calls=tool_calls)
