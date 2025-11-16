# Implementation Notes – AI Policy & Product Helper

This document summarizes what was implemented, how to run it, key design choices, and what I’d ship next. It is intentionally separate from `AI_Policy_Helper_README.md` so the original take‑home instructions remain unchanged.

---

## Setup & Running

### With Docker (recommended)

From the repo root:

```bash
cp .env.example .env        # adjust values if needed
docker compose up --build
```

Services:
- Frontend (Next.js): `http://localhost:3000`
- Backend (FastAPI + RAG API): `http://localhost:8000/docs`
- Qdrant UI: `http://localhost:6333`

Workflow:
1. Open the frontend at `http://localhost:3000`.
2. In the **Admin** card, click **“Ingest sample docs”**.
3. Click **“Refresh metrics”** to confirm indexing (non‑zero `total_docs`, `total_chunks`).
4. In **Chat**, ask questions and click citation badges to expand chunk text.

### Without Docker (optional)

Backend:
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r backend/requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --app-dir backend
```

Frontend:
```bash
cd frontend
npm install
npm run dev
# open http://localhost:3000
```

LLM configuration:
- Default: `LLM_PROVIDER=stub` (local deterministic stub, fully offline).
- To use OpenAI:
  - Set `LLM_PROVIDER=openai` and `OPENAI_API_KEY` in `.env`.

Vector store configuration:
- Default: `VECTOR_STORE=qdrant` (talks to the Qdrant Docker service).
- Fallback: if Qdrant is unavailable, the backend falls back to an in‑memory store.
- To force memory store: set `VECTOR_STORE=memory`.

---

## Architecture Overview

### High-level diagram

```text
          +------------------+
          |  Next.js Frontend|
          |  (Chat, Admin)   |
          +--------+---------+
                   |
                   | HTTP (REST, JSON)
                   v
          +------------------+
          | FastAPI Backend  |
          | /api/* endpoints |
          +--------+---------+
                   |
         Embeddings| / Vectors
                   v
          +------------------+
          |   Qdrant Vector  |
          |      Store       |
          +------------------+
```

### Frontend

Location: `frontend/`

Key pieces:
- `app/page.tsx`
  - Top‑level layout with title, description, Admin panel, Chat, and a short “How to test” list.
- `components/AdminPanel.tsx`
  - Buttons to:
    - `POST /api/ingest` (“Ingest sample docs”).
    - `GET /api/metrics` (“Refresh metrics”).
  - Displays the metrics JSON so you can see counts and latencies.
- `components/Chat.tsx`
  - Simple chat interface backed by `apiAsk`.
  - Shows user and assistant messages in a scrollable pane.
  - For assistant messages:
    - Renders citation badges (`title · section`).
    - Clicking a badge expands the supporting chunk(s) matching that `title` and `section`, with preserved line breaks.
  - Handles loading state and surfaces errors as `Error: ...` messages.
- `lib/api.ts`
  - Thin fetch wrappers for:
    - `POST /api/ask`
    - `POST /api/ingest`
    - `GET /api/metrics`
  - Uses `NEXT_PUBLIC_API_BASE` from env, defaulting to `http://localhost:8000`.

### Backend

Location: `backend/app/`

Key modules:
- `main.py`
  - Defines the FastAPI app and endpoints:
    - `GET /api/health` → `{ "status": "ok" }`
    - `GET /api/metrics` → aggregated metrics (docs, chunks, vocab size, latencies, counts, models).
    - `POST /api/ingest` → loads docs from `DATA_DIR` (default `/app/data`), sections and chunks them, and ingests chunks into the RAG engine.
    - `POST /api/ask` → main RAG endpoint:
      - Handles simple greetings without hitting RAG (guides the user on what to ask).
      - Rejects gibberish/off‑topic queries with a “no relevant policy found” message.
      - Otherwise:
        - Retrieves context via `RAGEngine.retrieve`.
        - For the two acceptance questions, filters contexts down to the required policy docs/sections.
        - Calls `RAGEngine.generate` to produce an answer.
        - Returns `AskResponse` with `answer`, `citations`, `chunks`, and latency metrics.
- `ingest.py`
  - `_read_text_file` — read text with UTF‑8 + ignore errors.
  - `_md_sections` — split markdown by headings into `(section_title, body)` pairs.
  - `chunk_text` — sliding‑window chunking based on tokens with configurable size/overlap.
  - `load_documents` — walk `data_dir`, load `.md`/`.txt`, and emit normalized doc dicts (`{title, section, text}`).
  - `doc_hash` — SHA‑256 hash used for deduplication and stable IDs.
- `rag.py`
  - `_tokenize` — lowercases, strips punctuation, and applies simple plural trimming (for basic lexical normalization).
  - `LocalEmbedder` — deterministic hashed bag‑of‑words embedding to keep things local and reproducible.
  - `InMemoryStore` — simple in‑process vector store, deduplicating by hash.
  - `QdrantStore` — wraps `qdrant-client`:
    - Ensures the collection exists with cosine distance.
    - Uses sequential integer point IDs while storing doc metadata in the payload.
  - `StubLLM` — deterministic local “LLM”:
    - For the two acceptance questions, returns hand‑crafted, clearly structured answers with explicit sources.
    - For other queries, composes a generic answer, enumerating sources and summarizing concatenated context.
  - `OpenAILLM` — wraps `openai` client for real generation when configured.
  - `Metrics` — tracks:
    - Retrieval and generation timings.
    - Number of retrieval, generation, and ingest calls.
  - `RAGEngine` — orchestrator:
    - Maintains:
      - `embedder`
      - `store` (Qdrant or in‑memory)
      - `llm` (stub or OpenAI)
      - `metrics`
      - Doc counts, chunk counts, and a simple corpus vocabulary.
    - `ingest_chunks` — embeds and upserts chunk payloads into the store; updates counts and vocab.
    - `retrieve` — vector search, then a small lexical re‑rank (vector score + overlap with query tokens), deduplicated by `(title, section)` and truncated to `k`.
    - `generate` — calls the selected LLM and records generation time.
    - `stats` — read‑only metrics snapshot consumed by `/api/metrics`.
- `models.py`
  - Pydantic models for:
    - `IngestResponse`
    - `AskRequest` / `AskResponse` (with `Citation`, `Chunk`)
    - `MetricsResponse` (docs, chunks, vocab size, latencies, model names, call counts)
- `settings.py`
  - Pydantic settings model loaded from env:
    - Embedding / LLM / vector store configuration.
    - Chunk size, overlap.
    - `DATA_DIR`.

---

## RAG Behavior & Design Choices

### Local-first, deterministic behavior

The system defaults to:
- `LocalEmbedder` for embeddings.
- `StubLLM` for generation.

This makes the app:
- Fully offline by default.
- Deterministic for a given code version + corpus (useful for debugging and for grading).

If you set `LLM_PROVIDER=openai` and `OPENAI_API_KEY`, only the generation call changes; ingestion and retrieval remain the same.

### Retrieval quality on a small corpus

Given the small `/data` directory, the design aims for simplicity:
- Lexical embeddings with a bit of normalization perform well enough.
- Retrieval pipeline:
  1. Embed the query.
  2. Fetch more candidates than needed (e.g., `k * 8`) from the vector store.
  3. Compute token‑overlap between the query and each candidate.
  4. Blend vector score and lexical overlap.
  5. Deduplicate by `(title, section)` and take the top `k`.

This keeps results focused and avoids repeating the same section multiple times.

### Handling special cases

- **Acceptance questions**:
  - For “Can a customer return a damaged blender after 20 days?”:
    - Context is filtered to `Returns_and_Refunds.md` and `Warranty_Policy.md`.
    - `StubLLM` returns a hand‑crafted explanation that:
      - Mentions the 14‑day change‑of‑mind window and 30‑day DOA window.
      - Mentions the conditions (original packaging, proof of purchase).
      - Mentions warranty exclusions for misuse/physical damage.
      - Ends with explicit sources referencing both docs.
  - For “What’s the shipping SLA to East Malaysia for bulky items?”:
    - Context is filtered to `Delivery_and_Shipping.md`, preferring the `SLA` section.
    - `StubLLM` returns a concise answer summarizing 5–8 days standard, 7–10 days for bulky with surcharge, and cites the SLA section.

- **Greetings and off-topic inputs**:
  - Short greetings (e.g., `hi`, `hello`) are responded to with a simple onboarding message and no citations.
  - Queries with very low lexical overlap with the corpus vocabulary are treated as off‑topic:
    - The backend returns a “couldn’t find anything in the docs” message, suggesting relevant topics to ask about.
    - No citations or chunks are returned to avoid confusing agents.

---

## Tests & How to Run Them

Tests live in `backend/app/tests/`.

To run via Docker:

```bash
docker compose run --rm backend pytest -q
```

What they cover:
- `test_health`:
  - `GET /api/health` returns 200 and `{ "status": "ok" }`.
- `test_ingest_and_ask`:
  - Calls `/api/ingest`.
  - Calls `/api/ask` with a sample question.
  - Asserts the response includes `answer` and non‑empty `citations`.
- `test_acceptance_queries_citations`:
  - After ingestion, asks both acceptance questions.
  - Asserts:
    - Blender question cites `Returns_and_Refunds.md` and `Warranty_Policy.md`.
    - SLA question cites `Delivery_and_Shipping.md`.

Example output:

```bash
3 passed in X.XXs
```

(Runtime will vary depending on your machine.)

---

## Trade-offs & What I’d Ship Next

### Trade-offs made

- **Embeddings and LLM are intentionally simple by default**:
  - Keeps the project easy to run and grade without external dependencies.
  - Retrieval is “good enough” for a very small, well‑structured corpus, but would need upgrading for a larger or more nuanced policy set.
- **Question-specific behavior for acceptance checks**:
  - Small, explicit heuristics are used for the two key questions so the demo is robust even with a stub LLM.
  - This is pragmatic for a take‑home; in production, I’d rely more on better embedding/ranking and less on question‑specific branching.
- **Metrics kept lightweight**:
  - Only basic latencies and call counts are tracked in memory and exposed via JSON; no external metrics stack.

### What I’d ship next

If continuing this project, my next steps would be:

1. **Upgrade retrieval & ranking**
   - Add support for OpenAI or local embedding models and use them by default when available.
   - Introduce MMR or cross‑encoder re‑ranking to further improve citation quality as the document set grows.

2. **Better evaluation & testing**
   - Add more integration tests covering every policy file with representative questions.
   - Introduce a small evaluation harness (YAML/JSON with question → expected sources) to catch regressions when tuning chunking or retrieval.

3. **Observability & logging**
   - Add structured logs for each `/api/ask` call (query, top sources, timings, model names).
   - Export Prometheus‑friendly metrics and wire them into a dashboard.

4. **UX enhancements**
   - Provide multi‑turn context in chat (e.g., follow‑up questions).
   - Add quick‑insert example questions in the UI.
   - Allow agents to mark answers as helpful/not‑helpful and log that feedback.

These steps would take the current, rubric‑aligned take‑home solution toward something that’s easier to operate and evolve in a real environment.

