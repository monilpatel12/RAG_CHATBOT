# agent.md — for coding agents in Cursor

Read `docs/PROJECT_CONTEXT.md` first. Do only the task in the current prompt. Nothing else.

## Scope
Phase 2 is in progress (Phase 1 data pipeline is done). Remaining work runs as phases A to E in `docs/ROADMAP.md`: Phase A (baseline end-to-end eval) is done (Dec 22); development of Phases B to E is done (Dec 22) and corpus v3 is built. The final testing pass ran on Dec 22 (`docs/ROADMAP.md` "Final testing pass"; results in `docs/PROJECT_CONTEXT.md`). After it, three retrieval fixes were built and corpus v4 is built (`docs/ROADMAP.md` "Retrieval fixes after the final testing pass"); their runs wait for the owner. Open: those runs, the owner's human checks (`label_check.csv`, `answer_sample.csv`, the app click-through) and the Backlog items marked "owner decides".
Allowed: the live question log (`live_log.py`) and DeepEval for two metrics (`quality/eval/run_deepeval.py`), both approved by the owner on Dec 25; reranker (`rerank.py`), hybrid retrieval (`retrieve.py`), the LLM client with failover (`llm.py`), answer generation (`generate.py`), the semantic cache (`cache.py`), the Streamlit UI (`app.py`), and eval (`quality/eval/`).
LLMs: only NVIDIA and Google Gemini, free tier, through the `openai` SDK.
Still out of scope: agents, the reasoning engine, human validation, stress testing, LangChain, Ollama or any local LLM, DeepSeek, OpenRouter, any paid model.

## Rules
- Python only. Keep it clean and small. One file, one job.
- Do not invent URLs, data, metrics, or results. If unsure, stop and leave a TODO. Never hardcode numbers for the resume.
- Do not add new tools, frameworks, or files without asking. Use only the stack in `docs/PROJECT_CONTEXT.md`.
- Do not change other files unless the prompt says so.
- Respect `robots.txt`: obey it, 1 sec delay, real User-Agent. Skip disallowed paths (see `docs/PROJECT_CONTEXT.md`).
- Keep raw data first: never embed directly from a live fetch. Save raw, then parse, then chunk.
- After each task, run the command in the prompt and report: what changed, what ran, what failed. No extra work.
- Do not run anything that takes more than about 1 minute (full parse, chunk, ingest, eval, downloads). Print the exact command for the user, stop, and wait for them to paste the output.
- Run Python with `.venv-gpu\Scripts\python.exe` (the project venv, with CUDA). Not `py -3.11`, not `.venv`. Exception: `quality/eval/run_deepeval.py` runs with `.venv-eval\Scripts\python.exe` (`requirements-eval.txt`). Install project packages only into `.venv-gpu`, DeepEval only into `.venv-eval`, and never install `fastembed` or `onnxruntime` there (`fastembed-gpu` and `onnxruntime-gpu` replace them).

## Files
Phase 1 data scripts live in `pipeline/` (run them from the project root, e.g. `.venv-gpu\Scripts\python.exe pipeline\parse.py`). Everything the app imports stays in the root.
- `pipeline/scraper.py` — crawl only (also `pipeline/fetch_missing.py`, `pipeline/fetch_pdfs.py`)
- `pipeline/fetch_helpcentre.py` — fetch HelpCentre answer pages (raw first; eval qnums held out)
- `pipeline/parse.py` — HTML/PDF to Markdown only
- `pipeline/chunk.py` — chunking + metadata only
- `pipeline/check_ingest.py`, `pipeline/count_raw.py` — checks
- `pipeline/sitemap_check.py` — compare the IRCC sitemap with `data/raw/`; writes `data/missing_urls.txt` and `data/removed_urls.txt`
- `ingest.py` — Postgres (chunks + pgvector vectors) + hybrid retrieve helpers only
- `pipeline/embed_gpu.py` — embed chunks with Qwen3-Embedding-0.6B on the GPU into the pgvector table `ircc_chunks_qwen3` (Dec 23; Qdrant before)
- `data/raw/`, `data/clean/`, `data/chunks.jsonl`
- `rerank.py` — cross-encoder reranking only
- `retrieve.py` — hybrid retrieval (BM25 + dense → RRF → rerank) only
- `llm.py` — LLM client with provider failover only
- `generate.py` — answer generation with citations only
- `cache.py` — semantic query cache only
- `live_log.py` — the redacted live questions and answers in Postgres (`live_questions`, deleted after 30 days) only; `--worst N` shows the lowest-graded
- `quality/guardrails.py` — guardrail checks on the way in (length, personal info, injection patterns, scope) and on the way out (citation retry, prompt leak), each with a switch; `--self-test` runs its example table
- `app.py` — Streamlit UI only
- `Dockerfile`, `requirements-space.txt`, `.dockerignore` — Hugging Face Space image only (CPU, models baked in, secrets from the Space settings)
- `quality/eval/fetch_helpcentre_questions.py` — collect HelpCentre eval questions
- `quality/eval/run_eval.py` — run eval, write results
- `quality/eval/judge.py` — grade retrieved passages against the official answers, compare runs
- `quality/eval/run_testset.py` — end-to-end eval on `quality/eval/data/testset.json` (answers as the app does, judges grade them), writes `quality/eval/results/report_<tag>.json`
- `quality/eval/data/questions.json` — eval questions
- `quality/eval/run_deepeval.py` — DeepEval faithfulness and answer relevancy on live answers (`--live`) or on a report (`--report TAG`), graded by the answer judge
- `quality/eval/` folders: scripts at the top, `data/` (question sets), `results/` (reports, judge cache, old results in `archive/`), `human_checks/` (CSV files the owner fills)
- `quality/stress.py` — retrieval under concurrent threads and the app's rate limits (fake LLM), writes `quality/stress_<tag>.json`
- `quality/eval/human_checks/label_check.csv`, `quality/eval/human_checks/answer_sample.csv` — human checks of the labels and the answer judge (owner fills them; agents never do)
- `quality/eval/results/archive/` — old retrieval eval results
- `docs/` — `PROJECT_CONTEXT.md` (decisions, results) and `PHASE2_PROMPTS.md` (agent prompts)

Never log, print or hardcode API keys. Never write prompts or responses to the Python logs; log only provider, model, token counts and latency. The one place live questions and answers are kept on purpose is the `live_questions` table (owner decision, Dec 25): redacted, deleted after 30 days, and stated in the app's notice. Keep those three true.

## Style
Small functions, clear names, no magic numbers in code (put them in one place at the top of the file). Log counts: pages fetched / parsed / chunks created. Fail loudly on bad input, don't silently skip it.
