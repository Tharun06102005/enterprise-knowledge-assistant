# Client Setup & Adaptation Guide

This guide explains how to adapt the **Enterprise Knowledge Assistant** for a new client or internal department with minimal code changes.

## 1. Environment & Infrastructure Isolation

Provision a dedicated database and environment file for each client deployment:

1. Copy `.env.example` to `.env` and configure:
   - `GROQ_API_KEY` — Client-scoped Groq API key (for separate billing and rate limits).
   - `DATABASE_URL` — Connection string pointing to the client's PostgreSQL 16+ database with the `pgvector` extension enabled (`CREATE EXTENSION IF NOT EXISTS vector;`).
2. Optional environment overrides:
   - `GROQ_MODEL` — Defaults to `openai/gpt-oss-120b`. Change if the client requires a different Groq model or if a model is deprecated/unavailable on the account.
   - `RAG_MIN_SIMILARITY` — Defaults to `0.25`. Raise it (e.g., `0.35`–`0.45`) to make answers stricter and reduce off-topic matches; lower it if valid queries miss relevant passages.
   - `UPLOAD_DIR` — Path for storing uploaded files (defaults to `backend/uploads`). Point to a persistent volume for containerized deployments.
   - `LOG_LEVEL` — Defaults to `INFO`. Set to `WARNING` in quieter production setups or `DEBUG` while tuning retrieval.
3. Frontend API URL and CORS:
   - Set `VITE_API_URL` when building the frontend (e.g., `VITE_API_URL=https://api.client.example.com npm run build`).
   - Update `allow_origins` in `backend/app/main.py` to include the client's deployed frontend domain instead of only localhost origins.

## 2. Rebranding & Behavior via `/settings`

No code edits are required to brand the assistant or tune response style for a new client:

1. Open the **Settings** page in the UI (or call `PUT /settings`).
2. Set:
   - **`company_name`** — Updates the sidebar branding and both the RAG and agent system prompts (`"You are the <company_name> knowledge assistant..."`).
   - **`assistant_tone`** — Choose `professional`, `concise`, `friendly`, or `technical`.
   - **`top_k`** — Number of chunks retrieved per query (`1`–`20`). Increase for long policy syntheses; decrease for tighter, faster answers.

To add a custom tone instruction, add an entry to `TONE_INSTRUCTIONS` in `backend/app/settings_service.py` and include it in the `AssistantTone` literal in both `backend/app/schemas.py` and `frontend/src/types.ts` (plus `TONE_OPTIONS` in `frontend/src/pages/SettingsPage.tsx`).

## 3. Onboarding the Client's Knowledge Base

1. Gather clean, text-selectable PDFs and `.txt` files (HR handbooks, SOPs, IT runbooks, product FAQs).
2. Upload each file via the **Documents** page or `POST /documents`.
3. Confirm each file shows status `indexed` with a non-zero chunk count.
   - If a PDF fails with `"No extractable text found"`, it is likely scanned images and must be OCR'd first.
4. Run 5–10 representative client questions in **Chat** and inspect the expandable source citations to verify retrieval accuracy. Adjust `top_k` (via `/settings`) and `RAG_MIN_SIMILARITY` (via env) as needed.

## 4. Customizing Chunking & Embedding Model

- **Chunk size / overlap**: Adjust `DEFAULT_CHUNK_SIZE` (`500` chars) and `DEFAULT_CHUNK_OVERLAP` (`100` chars) in `backend/app/rag.py`.
- **Embedding model**: Update `EMBEDDING_MODEL_NAME` in `backend/app/rag.py` and **always match `EMBEDDING_DIMENSION`** in `backend/app/models.py` to the new model's output size.

> **Important:** Changing the embedding model or dimension invalidates existing vectors. Drop/recreate or migrate the `chunks.embedding` column to `vector(<new_dim>)` and re-upload/re-index all documents so stored vectors and query vectors live in the same space.

## 5. Adding Custom Agent Tools

To integrate a client's internal systems (e.g., Jira, ServiceNow, Slack, CRM), add a tool in `backend/app/agent.py`:

1. Add a function definition JSON schema to `TOOL_DEFINITIONS` describing the tool name, purpose, and parameters.
2. Implement a validated handler function (e.g., `tool_lookup_order(...)`) returning a JSON-serializable `dict`.
3. Dispatch the new tool name inside `execute_tool()`. Errors raised as `ValueError` or `SQLAlchemyError` are automatically logged and returned safely to the LLM.
4. Update `build_agent_system_prompt()` to describe when the agent should choose the new tool.
5. Add unit tests in `backend/tests/test_agent.py` covering both success and failure cases.

## 6. Pre-Production Checklist

Before exposing a client deployment beyond a trusted local network:

- [ ] Put authentication and authorization in front of all API endpoints (e.g., OAuth2/SSO, reverse proxy, or JWT middleware).
- [ ] Restrict CORS `allow_origins` in `backend/app/main.py` to the exact client frontend origin(s).
- [ ] Replace default PostgreSQL credentials in `docker-compose.yml` / `.env` and store secrets in a vault/secret manager.
- [ ] Add automated PostgreSQL backups covering `documents`, `chunks`, `tickets`, and `app_settings`.
- [ ] Move uploaded files from local `UPLOAD_DIR` to durable object storage (S3/GCS/Azure Blob) if running multiple replicas.
- [ ] Add Alembic migrations for future schema changes instead of relying solely on `create_all()`.
- [ ] Verify the backend test suite (`pytest -v` in `backend/`) and frontend build (`npm run build` in `frontend/`) pass in CI.
