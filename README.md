# Enterprise Knowledge Assistant

An AI-powered internal knowledge assistant built as a monorepo with a **FastAPI** backend, a **React + Vite + TypeScript + Tailwind CSS** frontend, and **PostgreSQL with `pgvector`** for semantic search, cited Q&A, and tool-calling workflows.

## What It Does

- **Document Ingestion & Indexing** — Upload `.pdf` and `.txt` files (up to 10 MB). The backend extracts text page by page, splits it into overlapping chunks, generates 384-dimensional embeddings with `sentence-transformers/all-MiniLM-L6-v2`, and persists metadata and vectors in PostgreSQL (`pgvector`).
- **Grounded RAG Chat (`POST /ask`)** — Embeds user questions, retrieves the top-*K* most similar chunks using cosine similarity, and sends only that context to Groq (`openai/gpt-oss-120b`, configurable via `GROQ_MODEL`) with instructions to answer strictly from the provided excerpts and return cited sources (filename and page). If no relevant chunks meet the similarity threshold, it states that clearly instead of guessing.
- **Tool-Calling AI Agent (`POST /agent`)** — Uses Groq function calling to decide between three tools:
  - `search_documents` — runs RAG retrieval across uploaded documents.
  - `create_ticket` — validates and persists a support ticket to the `tickets` table.
  - `draft_email` — validates and drafts an email without sending it.
  Returns both the final answer and a structured log of every tool call (arguments, status, result, or error).
- **Runtime Settings (`/settings`)** — Configure the **company name**, **assistant tone** (`professional`, `concise`, `friendly`, or `technical`), and **number of chunks retrieved** (`top_k`, 1–20) from the UI or API. Settings persist in PostgreSQL and are applied dynamically to both RAG and agent prompts.

## Architecture

```mermaid
flowchart LR
    User["User Browser"] --> FE["Frontend (React + Vite + TS + Tailwind)"]
    FE -->|"REST JSON / Multipart"| API["Backend (FastAPI)"]

    subgraph Backend["FastAPI Services"]
        API --> Docs["Document Ingestion (pypdf + Chunker)"]
        API --> RAG["RAG Pipeline (Retriever + Prompt Builder)"]
        API --> Agent["AI Agent (Groq Tool Calling)"]
        API --> Settings["Settings Service"]
    end

    Docs --> Embed["all-MiniLM-L6-v2 (384-dim Embeddings)"]
    RAG --> Embed
    Agent --> RAG

    Docs -->|"Metadata + Vectors"| DB[("PostgreSQL + pgvector")]
    RAG -->|"Cosine Distance Query"| DB
    Agent -->|"Tickets Table"| DB
    Settings -->|"app_settings Table"| DB
    Docs --> Disk["Local Storage (UPLOAD_DIR)"]

    RAG --> Groq["Groq API (openai/gpt-oss-120b)"]
    Agent --> Groq
```

## Tech Stack

| Layer | Technology |
| --- | --- |
| **Frontend** | React 19, Vite 6, TypeScript 5.8, Tailwind CSS v4 |
| **Backend** | Python 3.10+, FastAPI, Pydantic v2, Uvicorn |
| **Database** | PostgreSQL 16 with `pgvector` (`pgvector/pgvector:pg16`), SQLAlchemy 2.0, `psycopg2-binary` |
| **Document Parsing** | `pypdf` (page-by-page PDF extraction) |
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions) |
| **LLM & Tool Calling** | Groq API (`openai/gpt-oss-120b`, configurable via `GROQ_MODEL`) |
| **Testing** | `pytest`, FastAPI `TestClient` (`httpx`) |
| **Local Infra** | Docker Compose |

## Repository Structure

```text
enterprise-knowledge-assistant/
├── backend/
│   ├── app/
│   │   ├── agent.py             # Groq tool-calling loop and tool handlers
│   │   ├── database.py          # SQLAlchemy engine, session, and init_db()
│   │   ├── main.py              # FastAPI app, routes, CORS, logging, error handlers
│   │   ├── models.py            # Document, Chunk, Ticket, and AppSettings models
│   │   ├── rag.py               # Extraction, chunking, embeddings, retrieval, Groq Q&A
│   │   ├── schemas.py           # Pydantic request/response schemas
│   │   └── settings_service.py  # Singleton settings helper and tone instructions
│   ├── tests/                   # pytest suite (documents, RAG, agent, settings)
│   ├── pytest.ini
│   └── requirements.txt
├── docker/
│   └── init.sql                 # Enables the pgvector extension on first startup
├── frontend/
│   ├── src/
│   │   ├── components/Icons.tsx
│   │   ├── pages/               # DocumentsPage, ChatPage, AgentPage, SettingsPage
│   │   ├── api.ts               # Typed API client
│   │   ├── App.tsx              # Sidebar shell and navigation
│   │   └── types.ts
│   ├── index.html
│   ├── package.json
│   └── vite.config.ts
├── .env.example
├── docker-compose.yml
├── README.md
└── SETUP.md                     # Guide for adapting the assistant to a new client
```

## Setup Steps

### Prerequisites

- **Docker Desktop** (or Docker Engine with Compose)
- **Python 3.10+**
- **Node.js 20+** and **npm**
- A **Groq API key** (`GROQ_API_KEY`)

### 1. Configure Environment Variables

Copy `.env.example` to `.env` in the repository root and set your Groq API key:

```bash
cp .env.example .env
```

Required variables:

| Variable | Description | Default in `.env.example` |
| --- | --- | --- |
| `GROQ_API_KEY` | API key for Groq LLM inference and tool calling | `your_groq_api_key_here` |
| `GROQ_MODEL` | Groq chat model used for RAG and agent tool calling | `openai/gpt-oss-120b` |
| `DATABASE_URL` | PostgreSQL connection URI | `postgresql://postgres:postgres@localhost:5433/enterprise_knowledge` |

Optional tuning variables: `RAG_MIN_SIMILARITY` (default `0.25`), `UPLOAD_DIR` (default `backend/uploads`), `LOG_LEVEL` (default `INFO`), and frontend `VITE_API_URL` (default `http://localhost:8000`).

### 2. Start PostgreSQL with `pgvector` (Docker)

```bash
docker compose up -d
```

Verify the database container is healthy:

```bash
docker compose ps
```

On first boot, `docker/init.sql` automatically runs `CREATE EXTENSION IF NOT EXISTS vector;`.

### 3. Run the Backend (FastAPI)

```bash
cd backend
python -m venv .venv
```

Activate the virtual environment:

- **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`
- **macOS / Linux:** `source .venv/bin/activate`

Install dependencies and start the server:

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Tables (`documents`, `chunks`, `tickets`, `app_settings`) are created automatically on startup.

> **First run note:** `sentence-transformers` downloads `all-MiniLM-L6-v2` lazily on the first upload or query that computes embeddings.

Run the backend test suite:

```bash
pytest -v
```

### 4. Run the Frontend (React + Vite)

In a separate terminal:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser. To create a production build:

```bash
npm run build
```

## API Documentation (`/docs`)

Once the backend is running, FastAPI exposes interactive OpenAPI documentation automatically:

- **Swagger UI:** [http://localhost:8000/docs](http://localhost:8000/docs)
- **ReDoc:** [http://localhost:8000/redoc](http://localhost:8000/redoc)
- **OpenAPI JSON:** [http://localhost:8000/openapi.json](http://localhost:8000/openapi.json)

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | Service health check |
| `GET` | `/documents` | List uploaded documents with chunk counts |
| `POST` | `/documents` | Upload a `.pdf` or `.txt` file, chunk, embed, and index it |
| `POST` | `/ask` | Ask a question via RAG and receive an answer with cited sources |
| `POST` | `/agent` | Run the Groq tool-calling agent and get answer + tool-call log |
| `GET` | `/settings` | Retrieve persisted assistant settings |
| `PUT` | `/settings` | Update `company_name`, `assistant_tone`, and `top_k` |

## Example API Requests

### Health Check

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "ok"
}
```

### Upload a Document (`POST /documents`)

```bash
curl -X POST http://localhost:8000/documents \
  -F "file=@./handbook.pdf;type=application/pdf"
```

```json
{
  "id": 1,
  "filename": "handbook.pdf",
  "content_type": "application/pdf",
  "file_size": 48210,
  "status": "indexed",
  "chunk_count": 12,
  "created_at": "2026-12-19T08:45:00Z"
}
```

### List Uploaded Documents (`GET /documents`)

```bash
curl http://localhost:8000/documents
```

### Ask a Question (`POST /ask`)

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the annual leave policy?"}'
```

```json
{
  "answer": "Full-time employees receive paid annual leave as outlined in handbook.pdf (Page 2).",
  "sources": [
    {
      "filename": "handbook.pdf",
      "page": 2
    }
  ]
}
```

### Run the Agent (`POST /agent`)

```bash
curl -X POST http://localhost:8000/agent \
  -H "Content-Type: application/json" \
  -d '{"message": "Create a high-priority ticket for VPN connection failures."}'
```

```json
{
  "answer": "I created high-priority support ticket #1 for your VPN connection issue (status: open).",
  "tool_calls": [
    {
      "tool_name": "create_ticket",
      "arguments": {
        "title": "VPN connection failures",
        "description": "User reported VPN connection failures.",
        "priority": "high"
      },
      "result": {
        "ticket_id": 1,
        "title": "VPN connection failures",
        "description": "User reported VPN connection failures.",
        "priority": "high",
        "status": "open"
      },
      "status": "success",
      "error": null
    }
  ]
}
```

### Get & Update Settings (`/settings`)

```bash
curl http://localhost:8000/settings

curl -X PUT http://localhost:8000/settings \
  -H "Content-Type: application/json" \
  -d '{
    "company_name": "Acme Corp",
    "assistant_tone": "concise",
    "top_k": 5
  }'
```

## Screenshots

> Add captured screenshots to `docs/screenshots/` and replace these placeholders with real images.

| View | Screenshot |
| --- | --- |
| **Documents Upload & File List** | `![Documents Page](docs/screenshots/documents.png)` *(placeholder)* |
| **Knowledge Chat with Expandable Citations** | `![Chat Page](docs/screenshots/chat.png)` *(placeholder)* |
| **AI Agent & Tool-Call Log** | `![Agent Page](docs/screenshots/agent.png)` *(placeholder)* |
| **Configurable Settings** | `![Settings Page](docs/screenshots/settings.png)` *(placeholder)* |

## Client Adaptation

For step-by-step instructions on rebranding, tuning retrieval, adding custom agent tools, and preparing a deployment for a new client, see [SETUP.md](SETUP.md).

## Limitations and Future Work

- **No authentication or multi-tenancy** — Current endpoints are unauthenticated and share a single knowledge base and settings row; add SSO/JWT auth and per-tenant isolation before multi-client production use.
- **No OCR for scanned PDFs** — `pypdf` extracts embedded text only; scanned image-based PDFs currently return an error. Add OCR (e.g., Tesseract or a vision model) for scanned documents.
- **Local file storage & synchronous ingestion** — Uploads are written to `UPLOAD_DIR` and embedded inline during the HTTP request. Moving storage to S3/GCS and ingestion to a background queue will improve scalability for large files.
- **Schema migrations** — Tables are created via `Base.metadata.create_all()`; adopt Alembic for versioned schema migrations in production.
- **Hybrid search & reranking** — Retrieval uses dense cosine similarity only. Adding BM25/keyword hybrid search, a cross-encoder reranker, and a `pgvector` HNSW index will improve recall and latency on larger corpora.
- **Streaming & ticket/document management UI** — Add token streaming in Chat, document deletion/re-indexing endpoints, and a dedicated Tickets view for items created by the agent.
