# agent.md — for coding agents in Cursor

Read `project_context.md` first. Do only the task in the current prompt. Nothing else.

## Scope
Phase 2 is in progress (Phase 1 data pipeline is done).
Allowed: reranker (`rerank.py`), hybrid retrieval (`retrieve.py`), the LLM client with failover (`llm.py`), answer generation (`generate.py`), the semantic cache (`cache.py`), the Streamlit UI (`app.py`), and eval (`eval/`).
LLMs: only NVIDIA and Google Gemini, free tier, through the `openai` SDK.
Still out of scope: agents, the reasoning engine, human validation, stress testing, LangChain, Ollama or any local LLM, DeepSeek, OpenRouter, any paid model.

## Rules
- Python only. Keep it clean and small. One file, one job.
- Do not invent URLs, data, metrics, or results. If unsure, stop and leave a TODO. Never hardcode numbers for the resume.
- Do not add new tools, frameworks, or files without asking. Use only the stack in `project_context.md`.
- Do not change other files unless the prompt says so.
- Respect `robots.txt`: obey it, 1 sec delay, real User-Agent. Skip disallowed paths (see `project_context.md`).
- Keep raw data first: never embed directly from a live fetch. Save raw, then parse, then chunk.
- After each task, run the command in the prompt and report: what changed, what ran, what failed. No extra work.
- Do not run anything that takes more than about 1 minute (full parse, chunk, ingest, eval, downloads). Print the exact command for the user, stop, and wait for them to paste the output.
- Use `py -3.11` to run Python; packages are installed in the global Python 3.11, not in .venv.

## Files
- `scraper.py` — crawl only
- `parse.py` — HTML/PDF to Markdown only
- `chunk.py` — chunking + metadata only
- `ingest.py` — Postgres + Qdrant + hybrid retrieve only
- `data/raw/`, `data/clean/`, `data/chunks.jsonl`
- `rerank.py` — cross-encoder reranking only
- `retrieve.py` — hybrid retrieval (BM25 + dense → RRF → rerank) only
- `llm.py` — LLM client with provider failover only
- `generate.py` — answer generation with citations only
- `cache.py` — semantic query cache only
- `app.py` — Streamlit UI only
- `eval/fetch_helpcentre_questions.py` — collect HelpCentre eval questions
- `eval/run_eval.py` — run eval, write results
- `eval/questions.json` — eval questions
- `eval/results.json` — eval output

Never log, print or hardcode API keys. Never log prompts or responses; log only provider, model, token counts and latency.

## Style
Small functions, clear names, no magic numbers in code (put them in one place at the top of the file). Log counts: pages fetched / parsed / chunks created. Fail loudly on bad input, don't silently skip it.
