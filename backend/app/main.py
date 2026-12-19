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
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.database import get_db, init_db
from app.models import Document
from app.schemas import DocumentResponse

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
) -> Document:
    """Accept a PDF or .txt upload, store it on disk, and persist its metadata."""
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

    document = Document(
        filename=sanitized_name,
        content_type=normalized_content_type,
        file_size=file_size,
        storage_path=str(saved_path),
        status="uploaded",
    )

    try:
        db.add(document)
        db.commit()
        db.refresh(document)
    except SQLAlchemyError as exc:
        db.rollback()
        if saved_path.exists():
            saved_path.unlink(missing_ok=True)
        logger.exception("Database error while saving metadata for %s", sanitized_name)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save document metadata.",
        ) from exc

    logger.info(
        "Uploaded document id=%s filename=%r content_type=%s size=%d",
        document.id,
        document.filename,
        document.content_type,
        document.file_size,
    )
    return document
