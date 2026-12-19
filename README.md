# Enterprise Knowledge Assistant

An AI-powered internal knowledge assistant built as a monorepo with a FastAPI backend, a React + Vite + TypeScript + Tailwind CSS frontend, and PostgreSQL with `pgvector` for semantic search and retrieval-augmented generation (RAG).

## Project Structure

- `backend/` — Python FastAPI service exposing the REST API (including `/health`).
- `frontend/` — React, Vite, TypeScript, and Tailwind CSS web application.
- `docker/` — Database initialization scripts (enables the `pgvector` extension).
- `docker-compose.yml` — Local PostgreSQL + `pgvector` container configuration.
- `.env.example` — Template for required environment variables (`GROQ_API_KEY`, `DATABASE_URL`).

## Getting Started

1. Copy `.env.example` to `.env` and fill in your values.
2. Start PostgreSQL with `pgvector`:
   ```bash
   docker compose up -d
   ```
3. Run the backend:
   ```bash
   cd backend
   python -m venv .venv
   # Activate the venv, then:
   pip install -r requirements.txt
   uvicorn app.main:app --reload
   ```
4. Run the frontend:
   ```bash
   cd frontend
   npm install
   npm run dev
   ```
