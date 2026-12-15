# IRCC RAG Chatbot

Answers Canadian immigration questions from official IRCC pages on canada.ca, with cited sources.
Details and decisions: `docs/PROJECT_CONTEXT.md`. Rules for coding agents: `AGENTS.md`.

## Run the app

Start Docker Desktop first (without it, the app hangs).

```
docker compose up -d
.venv-gpu\Scripts\python.exe -m streamlit run app.py
```

## Files

| Step | Files |
|------|-------|
| Data (Phase 1, done) | `pipeline/`: `scraper.py`, `fetch_missing.py`, `fetch_pdfs.py` → `parse.py` → `chunk.py`, then `ingest.py` (root; bge-base) and `pipeline/embed_gpu.py` (Qwen3, default) |
| Answering | `retrieve.py` (BM25 + dense → RRF → `rerank.py`), `generate.py`, `llm.py`, `cache.py`, `quality/guardrails.py` |
| UI | `app.py` |
| Checks | `pipeline/check_ingest.py`, `pipeline/count_raw.py`, `pipeline/sitemap_check.py` |
| Eval | `quality/eval/run_testset.py` on `quality/eval/testset.json` (main), `quality/eval/run_eval.py` + `quality/eval/judge.py` (retrieval only). Old results: `quality/eval/archive/` |

## Setup

Run every script from the project root, e.g. `.venv-gpu\Scripts\python.exe pipeline\check_ingest.py`.

Python with CUDA in `.venv-gpu`; see the notes at the top of `requirements.txt`.
Copy `.env.example` to `.env` and add `NVIDIA_API_KEY` and `GEMINI_API_KEY`.
