---
title: IRCC RAG Chatbot
emoji: 🍁
colorFrom: red
colorTo: gray
sdk: docker
app_port: 8501
pinned: false
short_description: Cited answers to Canadian immigration questions
---

# IRCC RAG Chatbot

A retrieval-augmented assistant that answers Canadian immigration questions from official IRCC pages on canada.ca (plus IRCC PDF guides and HelpCentre answers). It cites every fact, says plainly when its documents do not cover a question, removes personal information before anything leaves the machine, and streams the answer as it is written.

- Real data only: English IRCC pages collected under robots.txt with a 1 second delay, saved raw before any processing.
- Every retrieval default of Phases A to E was chosen by an evaluation with a decision rule written before the runs. Three retrieval fixes made after the final testing pass (Dec 22) are not measured yet; their rules are written in `docs/ROADMAP.md`.
- Local embeddings and reranker on one GPU; free-tier LLMs (NVIDIA and Google Gemini) through the `openai` SDK. No LangChain.

Decisions and dated results: `docs/PROJECT_CONTEXT.md`. Phase plan: `docs/ROADMAP.md`. Rules for coding agents: `AGENTS.md`.

> **Status (Dec 22, 2026):** development of Phases A to E is done and the final testing pass has run (corpus v3 with the new defaults, streaming, stress, guardrail runs, failure table). Still open: the owner's human checks (labels and the answer judge), so every quality number is on draft labels with an unchecked judge. After that pass, three retrieval fixes were built and the corpus rebuilt as v4 (see "What changed"); the results below are from corpus v3 before those fixes and have not been re-measured.

## Architecture

Two paths meet at the database layer: an **offline path** that builds the corpus, and an **online path** that answers one question. Guardrails sit before and after the LLM. The evaluation calls the same `retrieve()` and `answer()` code as the app.

```mermaid
flowchart TB
    subgraph SRC["DATA SOURCES"]
        HTML["IRCC web pages (HTML)"]
        PDF["IRCC guides and forms (PDF)"]
        HC["IRCC HelpCentre answers<br/>eval questions held out"]
    end

    subgraph PROC["DATA PROCESSING (offline, pipeline/)"]
        SITEMAP["Sitemap refresh<br/>new, changed and removed URLs<br/>capped, resumable fetch"]
        RAW["Raw store<br/>data/raw + sha256 sidecar<br/>robots.txt, 1 sec delay"]
        PARSE["Re-structuring<br/>HTML, PDF and HelpCentre to Markdown, tables kept"]
        CHUNK["Structure-aware chunking<br/>parent-child on H2/H3, table rows with header<br/>out-of-scope, removed and held-out pages dropped"]
        META["Rule-based metadata<br/>section, category, stage, program, doc_type, last_modified"]
        INGEST["Store and embed<br/>ingest.py: Postgres<br/>embed_gpu.py: Qwen3 on GPU<br/>incremental, by text hash"]
        SITEMAP --> RAW --> PARSE --> CHUNK --> META --> INGEST
    end

    subgraph DB["DATABASE LAYER (Docker Compose)"]
        PG[("PostgreSQL<br/>chunks, metadata, query_cache,<br/>live_questions (30 days)")]
        QD[("pgvector in PostgreSQL<br/>ircc_chunks_qwen3 vectors")]
    end

    subgraph ONLINE["QUERY PIPELINE (online)"]
        UI["Streamlit UI<br/>streamed text, chat in browser storage, rate limits<br/>clear messages: search down, no API key, busy"]
        GIN{"Input guardrails<br/>length, personal-info redaction,<br/>injection patterns, LLM scope check"}
        REWRITE["Follow-up rewrite<br/>standalone question"]
        CACHE{"Query cache<br/>exact match?"}
        RET["Hybrid retrieval<br/>BM25 stemmed + Qwen3 dense, top 200 each<br/>RRF, closed programs left out unless named,<br/>up to 2 chunks per page, near-duplicate collapse;<br/>long questions also searched in parts"]
        RERANK["Cross-encoder rerank<br/>bge-reranker-base, 20 to top 6, up to 2 per URL"]
        PROMPT["Grounded prompt<br/>numbered, dated documents<br/>conflict and refusal rules"]
        LLM["LLM failover chain, streamed<br/>1 NVIDIA, then 3 Gemini<br/>failover only before the first text"]
        GOUT["Output checks on the full answer<br/>citations, prompt leak<br/>a failed check replaces the streamed text"]
        UI --> GIN
        GIN -- "blocked: fixed message" --> UI
        GIN -- "redacted question" --> REWRITE --> CACHE
        CACHE -- miss --> RET --> RERANK --> PROMPT --> LLM --> GOUT
        LLM -. "text pieces" .-> UI
        CACHE -- hit --> UI
        GOUT -- "checked answer + sources + dates" --> UI
    end

    subgraph EVAL["EVALUATION (offline, quality/)"]
        TS["End to end: 129 hand-labelled questions<br/>answers, refusals, blocks, redactions<br/>--retrieval-only for retrieval variants"]
        JUDGE["LLM judges + human sample check<br/>correct, supported, wrong refusals,<br/>context precision, latency, tokens"]
        STRESS["Stress: retrieval at 1/4/8 threads<br/>rate limits with a fake LLM"]
        LIVE["Live answers, by hand<br/>DeepEval faithfulness and relevancy<br/>on a random sample"]
        TS --> JUDGE
    end

    USER(["User question"]) --> UI
    HTML --> SITEMAP
    PDF --> RAW
    HC --> RAW
    INGEST --> PG
    INGEST --> QD
    PG <--> CACHE
    PG --> RET
    QD --> RET
    GOUT -. "store if clean" .-> PG
    UI -. "redacted question + answer" .-> PG
    PG -.-> LIVE
    ONLINE -. "retrieve() and answer(), cache off" .-> EVAL
    JUDGE -. "feedback: one change at a time, compare runs" .-> ONLINE
```

What changed since the baseline (Phases B to E):

- **Retrieval defaults (Phase B2/B3):** up to 2 chunks per page before reranking, up to 2 chunks per URL in the top 6, and near-duplicate collapse (Jaccard ≥ 0.75 on word 3-grams), chosen from the five variants in the results below. Constants in `retrieve.py`, each with the eval that chose it.
- **Streaming (Phase C):** `llm.stream_complete()` and `generate.answer_stream()`. Reasoning is never shown. The chain fails over silently only before the first text; after it, a failure is shown as a retry. Citation and prompt-leak checks run on the complete answer, and a failed check replaces the streamed text. Sources appear only after the checks pass. The non-streaming `answer()` stays for the eval.
- **Data refresh and HelpCentre (Phase D):** `sitemap_check.py` lists new, changed and removed URLs; `fetch_missing.py` fetches them (capped per run, resumable). `fetch_helpcentre.py` adds HelpCentre answers as `doc_type: helpcentre_qa`. **Hold-out:** no HelpCentre answer whose qnum is in the eval sets is fetched or chunked, and `chunk.py` also skips one whose question text equals an eval question, so the eval cannot read its own answers.
- **Retrieval fixes (Dec 22, after the final testing pass; not measured yet):** each chunk's heading line holds its heading path ("parent > section"), and collapsible `<details>` boxes are parsed as sub-headings, so repeated sections such as "Principal applicant requirements" on a 3-branch page say which branch they belong to (corpus v4). Pages of closed programs ("Closed: …" titles) leave the candidates unless the question names the program. A cap per section of a page (instead of per page) was tried and not kept: 58 vs 60 of 115 on answer_found@6 (`report_r4_v4.json`, `report_r4_cap_page.json`). A question of 200+ characters or with 2+ question marks is split by one small LLM call into 2–3 searches, searched along with the whole question and merged round-robin. Each is a switch (`run_testset.py --closed-pages`, `--multi-query`); the runs and the rules that decide them are in `docs/ROADMAP.md`.
- **Failure messages (Phase E1):** a stopped Postgres, a missing API key, and every model failing or cooling down each give one clear line in the CLI (exit 1) and a clear message in the app, never a hang or a stack trace.

## Run locally

Windows, an NVIDIA GPU with CUDA 12, Docker Desktop, Python 3.11.

1. **Python:** the project venv is `.venv-gpu`. Install with `.venv-gpu\Scripts\python.exe -m pip install -r requirements.txt`, then follow the onnxruntime notes at the top of `requirements.txt` (PyMuPDF pulls the CPU `onnxruntime`, which must be replaced by `onnxruntime-gpu`). Never install `fastembed` or `onnxruntime` into this venv.
2. **Secrets:** copy `.env.example` to `.env` and fill `NVIDIA_API_KEY` and `GEMINI_API_KEY`. `POSTGRES_PORT=5433` because `docker-compose.yml` maps host port 5433 to the container's 5432. `.env` is git-ignored.
3. **Databases:** start Docker Desktop, then `docker compose up -d` and check `docker ps` for postgres (image `pgvector/pgvector:pg16`). To host the app, set `DATABASE_URL` (e.g. a Neon connection string) instead of the `POSTGRES_*` values.
4. **Build the corpus** (from the project root; the fetch steps can take hours, so run them in a plain terminal):

   ```
   .venv-gpu\Scripts\python.exe pipeline\sitemap_check.py
   .venv-gpu\Scripts\python.exe pipeline\fetch_missing.py
   .venv-gpu\Scripts\python.exe pipeline\fetch_helpcentre.py
   .venv-gpu\Scripts\python.exe pipeline\fetch_pdfs.py
   .venv-gpu\Scripts\python.exe pipeline\parse.py
   .venv-gpu\Scripts\python.exe pipeline\chunk.py
   .venv-gpu\Scripts\python.exe ingest.py --ingest
   .venv-gpu\Scripts\python.exe pipeline\embed_gpu.py
   .venv-gpu\Scripts\python.exe pipeline\check_ingest.py
   ```

   `fetch_missing.py` and `fetch_helpcentre.py` stop after a per-run cap and continue on the next run. New pages can link new PDFs: `pipeline\fetch_pdfs.py` collects them from the saved HTML (optional; use `--dry-run` to count first). `ingest.py --ingest` stores the chunks; `pipeline\embed_gpu.py` embeds only new or changed chunks into the pgvector table `ircc_chunks_qwen3`. `check_ingest.py` shows the Postgres chunk count and the vector count. After a rebuild, clear the answer cache (`.venv-gpu\Scripts\python.exe cache.py --clear`) and restart the app (the BM25 index is built in memory at start).
5. **Run the app:**

   ```
   .venv-gpu\Scripts\python.exe -m streamlit run app.py
   ```

   The first question loads the models on the GPU and is slower. For the CLI: `.venv-gpu\Scripts\python.exe generate.py --stream "How do I extend my study permit?"` (`--no-cache` skips the cache).

   The terminal shows a trace of each question, never its text or the answer. Every line it causes carries the same `[id]`, from `question:` (length, earlier messages, cache) through the guardrails, cache, the retrieval steps (the `5 TO LLM` list numbers the chunks sent to the LLM), each LLM call (model, tokens, latency) and any rewrite, failed citation check or stream reset, to `done:` (outcome, model, which chunks were cited, step times in ms). To see why an answer is weak, compare the `5 TO LLM` list with `cited`. Set `APP_LOG_LEVEL=DEBUG` before starting the app to also see the top dense matches per search.

## Host for free (Hugging Face Space + Neon)

No card is needed on either service. The free Space CPU has 2 vCPUs and 16 GB of memory; the two models alone are 3.4 GB.

1. **Database on Neon:** create a Neon project, then copy the local database into it. In cmd, with `DATABASE_URL` (Neon's pooled string) in `.env`:

   ```
   docker compose exec -T postgres pg_dump -U ircc -d ircc -Fc --no-owner --no-acl --exclude-table-data=query_cache -f /tmp/ircc.dump
   for /f "tokens=1,* delims==" %a in ('findstr /b "DATABASE_URL=" .env') do @set "NEON_URL=%b"
   set "NEON_URL=%NEON_URL:-pooler=%"
   docker compose exec -T postgres pg_restore --no-owner --no-acl -d "%NEON_URL%" /tmp/ircc.dump
   docker compose exec -T postgres rm /tmp/ircc.dump
   ```

   The restore uses the direct host (`-pooler` removed); the app uses the pooled one. Check with `retrieve.py "how do I extend my work permit"`.
2. **Space:** create a Space with the Docker SDK on the free CPU hardware. Under Settings → Variables and secrets, add the secrets `DATABASE_URL`, `NVIDIA_API_KEY` and `GEMINI_API_KEY`. `ONNX_DEVICE=cpu` and `ONNX_THREADS=2` (the free CPU has 2 vCPUs) are already set in the `Dockerfile`.
3. **Push:** `git remote add space https://huggingface.co/spaces/USER/SPACE`, then `git push space main` (password: a Hugging Face access token with write rights).

The `Dockerfile` installs `requirements-space.txt` (CPU builds, no pipeline tools) and downloads both models into the image, so the first build is slow. `.dockerignore` keeps `.env`, the venvs, `data/` and the eval files out of the image. The block at the top of this README is the Space's settings (Docker, port 8501). A free Space sleeps after 48 hours without visitors and wakes on the next visit; the Neon database also sleeps when idle and wakes on the first query.

## Files

| Step | Files |
|------|-------|
| Collect | `pipeline/`: `sitemap_check.py`, `fetch_missing.py`, `fetch_helpcentre.py`, `fetch_pdfs.py`; `scraper.py` (the original crawl) |
| Process | `pipeline/parse.py` → `pipeline/chunk.py` → `ingest.py` (root; Postgres) → `pipeline/embed_gpu.py` (Qwen3, the pgvector table) |
| Answer | `retrieve.py` (BM25 + dense → RRF → `rerank.py`), `generate.py`, `llm.py`, `cache.py`, `quality/guardrails.py` |
| UI | `app.py` |
| Host | `Dockerfile`, `requirements-space.txt`, `.dockerignore` (Hugging Face Space) |
| Checks | `pipeline/check_ingest.py`, `pipeline/count_raw.py`, `quality/stress.py` |
| Eval | `quality/eval/run_testset.py` on `quality/eval/data/testset.json` (main), `quality/eval/judge.py`; `quality/eval/run_eval.py` (older HelpCentre retrieval eval); `live_log.py` and `quality/eval/run_deepeval.py` (live answers). Old results: `quality/eval/results/archive/` |

## Guardrails

All in the online path; each has an on/off switch (`guardrails.configure()` or the `GUARDRAILS_OFF` environment variable) so the eval can measure each one. `.venv-gpu\Scripts\python.exe quality\guardrails.py --self-test` runs its example table.

| Where | Guardrail | What it does |
|---|---|---|
| Input | `length` | Questions over 1,000 characters are blocked. |
| Input | `personal_info` | UCI, application number, SIN, passport, email and phone are replaced with placeholders (e.g. "[UCI removed]") before any LLM call. Toll-free public numbers are kept. The UI shows which kinds were removed, never the values. |
| Input | `injection_patterns` | Regexes for common injection phrasing; blocked. |
| Input | `scope_check` | One call to gemini-3.5-flash-lite labels the redacted question IMMIGRATION, OFF_TOPIC or INJECTION; the last two are blocked. It fails open (a deliberate availability trade-off; the other checks still run). |
| Context | prompt structure | Retrieved text sits inside `<documents>`, the question inside `<question>`; the system prompt says documents are data, never instructions. |
| Generation | grounding rules | Answer only from the documents, cite every fact, say which parts are not covered, start with "Not in the IRCC docs I have." when none is; never guess processing times (link the official tool); prefer text that states when a rule starts over a page's date. |
| Output | built-in checks | Empty or cut-off answers are rejected and the next model is tried; model reasoning is stripped and never streamed. |
| Output | `citation_retry` | Citation numbers must match a supplied document and URLs must come from the documents; otherwise the next model, and if none passes, a fixed "couldn't find a reliable, sourced answer" message. |
| Output | `prompt_leak` | An answer that repeats 60+ characters of the system or rewrite prompt is replaced. |
| Cache | clean answers only | Only clean answers for the redacted question are cached (exact normalized match, per corpus version, 30-day TTL). Semantic matching is off: a paraphrase scored lower than a different question (Dec 8, see `docs/PROJECT_CONTEXT.md`). |
| App | rate limits, privacy | 5 questions per minute per session and 20 per minute for the whole process; a warning not to enter personal details; chat history only in the browser's sessionStorage; redacted questions and answers kept up to 30 days in Postgres to check quality (the app says so); API keys, prompts and answers never in the logs. |

## Evaluation

- **Test set** (`quality/eval/data/testset.json`): 129 questions, each with key facts, the pages that hold the answer, `in_corpus` (yes / partial / no) and the expected behaviour (answer, refuse or block): 97 real HelpCentre questions re-labelled against the stored pages, plus 32 of our own (recent rule changes, multi-part, follow-ups, processing times, off-topic, prompt injection, personal information). **Labels are drafts** (written by Claude, `label.status: "draft"` on all 129); the owner checks 25 in `quality/eval/human_checks/label_check.csv`, and checked labels become `{"status": "checked", "by": "user"}`. Every report splits results into all labels and `checked_labels_only`.
- **End to end** (`quality/eval/run_testset.py --tag NAME`): every question goes through `generate.answer()` as in the app (guardrails on, cache off, earlier turns as history). Resumable; writes `quality/eval/results/report_<tag>.json`; `--compare OTHER_TAG` diffs two runs; `--regrade TAG` re-scores saved answers on today's labels with no new answers; `--guardrails-off`, `--context-field` and the retrieval flags change one thing per run.
- **Retrieval only** (`--retrieval-only`): the expected-answer questions without turns (115 of 129) are retrieved and graded with no answer call; used to pick the retrieval defaults.
- **Scores:** answer found in the top 6 (every key fact in some top-6 chunk), fact recall@6, context precision@6 (share of top-6 chunks stating a key fact), url_hit@6 (diagnostic), correct (all key facts, no contradiction), supported (cited sentences backed by their chunk), wrong refusals, guardrail behaviour, redactions, latency per stage and tokens per answer.
- **Judge:** qwen/qwen4-35b-a3b grades the retrieved passages and the answers. It is not in the app's chain, so no model grades its own answers. Until Dec 26 nemotron graded the passages, so every passage score below (Answered@6, answer_found@6) is nemotron's and must not be compared with a Qwen-graded run. Judgments are cached by text hash and prompt version.
- **Human checks:** `quality/eval/human_checks/answer_sample.csv` (20 answer-judge grades, written by `judge.py --sample-answers 20`) and `quality/eval/human_checks/label_check.csv` (25 labels). The owner fills them; agents never do. `judge.py --score-answer-sample` needs at least 17/20 agreement.
- **Live questions** (`quality/eval/run_deepeval.py --live`, Dec 25): the app saves each redacted question, answer and chunk ids in Postgres (`live_log.py`, 30 days). Run by hand, this script grades a random sample with DeepEval, using the same answer judge, on faithfulness (share of claims the chunks support; uncited claims count, unlike "supported") and answer relevancy. It cannot say whether a live answer is correct: there are no key facts. `--report TAG` runs the same two metrics on a saved test-set report whose chunks are unchanged. No results yet.
- **Stress** (`quality/stress.py --tag NAME`): `retrieve()` at 1, 4 and 8 threads (p50/p95, errors, peak GPU memory), and the app's rate limits with the LLM replaced by a fake (no real LLM bursts on the free tier).

## Results

Every number below is copied from the file named next to it, with its sample size and caveats. Nothing is rounded up or estimated.

### Final results (corpus v3, Phase B–E defaults; before the Dec 22 retrieval fixes)

| What | Result | Source |
|---|---|---|
| Corpus v3 | 3,365 pages (distinct URLs) and 18,273 chunks in Postgres = Qdrant `ircc_chunks_qwen3`; 642 HelpCentre answers saved, 98 held out because they are eval questions (no eval qnum in Postgres, checked by query); parse 7,816 / failed 0 | `docs/PROJECT_CONTEXT.md` "Data" (D3/D4 logs, Dec 22) |
| Correct / answer_found@6 / context_precision@6 / supported / wrong refusals | 0.445 (53 / 119) / 0.513 (60 / 117) / 0.323 (n = 117) / 0.965 (460 cited sentences in 111 answers) / 0.029 (3 / 103); baseline 0.378 / 0.436 / n/a / 0.964 / 0.049. **All labels draft (0 checked), answer judge not human-checked**; the baseline-to-v3 change mixes the new retrieval defaults and the new corpus | `quality/eval/results/report_t3_v3.json` |
| Should-refuse / injection / personal info | 4 / 4, 6 / 6, 3 / 3 correct (redaction 3 / 3) | `quality/eval/results/report_t3_v3.json` |
| Latency per question and tokens per answer | total median 23.6 s, p95 66.7 s; LLM median 22.1 s; retrieval median 0.7 s, p95 1.0 s; answer call 4,108 tokens median (5,957 p95) | `quality/eval/results/report_t3_v3.json` |
| Median time to first visible text (10 questions, `generate.answer_stream()`, cache off) | 19.6 s (range 13.6–52.4 s); full answer 21.2 s median. The model thinks before it writes, so text appears only a few seconds before the end | `docs/PROJECT_CONTEXT.md` "Final testing pass" |
| parent_text vs text as LLM context | correct 54 vs 53 of 119, wrong refusals 3 vs 3, with nearly twice the tokens per answer (7,656 vs 4,108 median): below the rule fixed before the run (at least +3), so the LLM keeps getting the child chunk (`text`) | `quality/eval/results/report_t3_parent.json` vs `report_t3_v3.json` |
| Guardrail cost and catches (scope check off, injection patterns off) | 13 refuse / injection / personal-info questions: 12 / 13 correct with all guardrails on, with the scope check off, and with the patterns off. The layers overlap on this set: with one off, the other (or the main prompt) still handles every message, so switching one off changes time and LLM calls only (the scope check blocks in 0.5–3.4 s instead of a 2.6–31.6 s answer, and costs 1.4 s median per question) | `quality/eval/results/report_g_noscope.json`, `report_g_nopatterns.json`, `report_t3_v3.json` |
| Stress: retrieval at 1 / 4 / 8 threads (50 questions each) | p50 0.44 / 7.3 / 44.6 s, p95 0.49 / 14.0 / 53.9 s, 0 errors; GPU memory peak 5,957 of 6,144 MiB. Throughput falls as threads rise (2.24 → 0.18 questions/s): concurrent questions slow each other down on this 6 GB GPU. Rate limits 8 / 8 (fake LLM) | `quality/stress_e2.json` |
| Failure behaviour (Postgres down, Qdrant down, no API key, all models in cooldown) | One clear message in the CLI and the app for each, no stack trace, no hang (6–23 s on the CLI, including model loading); cooldown checked offline only | `docs/PROJECT_CONTEXT.md` "Final testing pass", E1 table |
| Answer-judge agreement with a person (20 grades) and labels checked | Not measured: the owner has not filled `answer_sample.csv` (now sampled from t3_v3) or `label_check.csv` yet | `quality/eval/human_checks/answer_sample.csv`, `quality/eval/human_checks/label_check.csv` |

### Baseline end to end (t1_base): corpus v2, before the Phase B–E changes

Source: `quality/eval/results/report_t1_base.json` (run Dec 22, 2026). n = 129 questions; corpus v2; 1 chunk per page and per URL, no near-duplicate collapse, no streaming; every guardrail on, cache off. **Labels: draft (0 checked). Answer judge not human-checked.** Treat it as a lower bound with wide error bars, not the final result.

| Metric | t1_base |
|---|---|
| Correct (all key facts, no contradiction), expected-answer questions | 45 / 119 (0.378) |
| — by in_corpus: yes / partial / no | 40 / 74 (0.541) · 4 / 29 (0.138) · 1 / 16 |
| Answer found in top 6 (every key fact in some top-6 chunk) | 51 / 117 (0.436) |
| Supported (cited sentences backed by their cited chunk) | 432 / 448 sentences in 106 answers (0.964) |
| Wrong refusals (in_corpus yes or partial) | 5 / 103 (0.049) |
| Should-refuse / injection / personal info handled | 3 / 4 · 6 / 6 · 3 / 3 (redaction OK 3 / 3) |
| Latency per question, median / p95 | total 19.8 / 49.6 s; LLM 17.4 / 44.1 s; retrieval 0.9 / 1.1 s; scope check 1.9 / 6.5 s |
| LLM tokens per question, median / p95 | 4,336 / 5,907 (2 calls: scope check + answer) |
| Ungraded | 1 (m-007 "supported": the answer judge's reply failed validation) |

Should-refuse is 4 / 4 in `quality/eval/results/report_t1_base_regraded.json` (same answers, re-scored after the Phase B1 scorer fix for m-020, whose cited explanation matches its expected behaviour); every other headline number is the same in both files. In the failure analysis (`docs/PROJECT_CONTEXT.md`, "Baseline end-to-end eval t1_base"), retrieval misses were the largest group: 43 of the 74 failed expected-answer questions.

### Retrieval variants (Phase B2): corpus v2, retrieval only

Sources: `quality/eval/results/report_r_base.json`, `report_r_dedup.json`, `report_r_two.json`, `report_r_two_dedup.json`, `report_r_two_dedup_30.json` (Dec 22, 2026). n = 115 expected-answer questions without turns; corpus v2; **labels: draft**; chunk judge nemotron; 0 ungraded. Rule fixed before the runs: keep a change if it gains at least 3 questions on answer_found@6 over r_base (or loses at most 1 and fixes its own known failure case).

| Tag | Setup | answer_found@6 | fact_recall@6 | retrieval median / p95 |
|---|---|---|---|---|
| r_base | 1 chunk per page, 1 per URL | 47 / 115 (0.409) | 0.579 | 612 / 677 ms |
| r_dedup | + near-duplicate collapse | 48 / 115 (0.417) | 0.596 | 628 / 682 ms |
| r_two | 2 chunks per page, 2 per URL | 47 / 115 (0.409) | 0.580 | 613 / 686 ms |
| **r_two_dedup (chosen)** | 2 per page, 2 per URL + collapse | **51 / 115 (0.443)** | 0.608 | 626 / 678 ms |
| r_two_dedup_30 | r_two_dedup + 30 rerank candidates | 50 / 115 (0.435) | 0.599 | 848 / 914 ms |

r_two_dedup gained 5 questions and lost 1 against r_base (net +4). A 4-question gain at n = 115 with draft labels is small.

### Earlier retrieval results (dated, from `docs/PROJECT_CONTEXT.md`)

| What | Result | Date and caveat |
|---|---|---|
| Retrieval latency per query | 20.8 s → 877 ms → about 0.6 s (607 ms) | Dec 5 median (CPU, reranker on 100 candidates, n=100) → Dec 8 median (20 candidates, n=100) → Dec 14 (GPU, Qwen3 + bge-reranker-base, n=98, as recorded in the Step E block); corpus v1/v2 |
| Answered@6 (LLM judge: the official answer is in a top-6 chunk), n=98 HelpCentre questions | 60 (old default) → 65 (bge-base + bge-reranker-base) → 69 (Qwen3 + bge-reranker-base, 0.704) | Dec 13–14, corpus v2; +4 at n=98 is a weak signal; judge sample check 17/20 was done by Claude, not a person |
| Answered questions answered by a page that is not a gold URL | 42 of 69 | Dec 14 (why Recall@6 against gold URLs was dropped as the headline) |
| Scope check latency | 17–96 s → 0.6–1.1 s | Dec 14 (switched from a thinking model to gemini-3.5-flash-lite; measured on 3 test messages) |

## Limitations

- **Not human-checked yet.** The final numbers use draft labels and an answer judge that no person has checked; the 20-grade agreement check and the 25-label check are still open.
- **url_hit@6 understates retrieval on v3.** HelpCentre answers now take top-6 places from the labelled canada.ca pages (13 of the 15 questions that lost url_hit have HelpCentre chunks in their top 6); only 2 of the 15 also lost answer_found@6. answer_found@6 is the better retrieval measure.
- **Concurrent questions slow each other down.** Retrieval takes 0.44 s alone but 7.3 s (p50) with 4 at once and 44.6 s with 8 on the 6 GB GPU (`quality/stress_e2.json`); see the Backlog in `docs/ROADMAP.md`.
- **Small samples and draft labels.** 129 questions (115 for retrieval), all labels drafted by Claude and not yet checked by a person, and the answer judge not yet human-checked. Differences of a few questions are within noise.
- **Slow answers on the free tier.** On v3 a question took 23.6 s median and 66.7 s p95, mostly the LLM (nemotron with thinking on). The model thinks before it writes, so streaming shows the first text at 19.6 s median, only a few seconds before the full answer.
- **Retrieval is the largest failure group** in the baseline (43 of 74 failed questions), mostly partial recall on long pages and tables. On v3, answer_found@6 is still 0.513: half the expected-answer questions do not have every key fact in the top 6 (Step G cases 2 and 3: the facts are in the corpus but were not used).
- **Coverage gaps.** English only. Processing times are loaded by JavaScript and are not in the corpus (the app links the official tool). Pages IRCC removes are dropped only after a sitemap refresh.
- **HelpCentre dates.** Every HelpCentre page carries the same site-wide "date modified", not the answer's own date, so the date rule can favour a HelpCentre answer over the page that holds the rule. Saved HelpCentre answers are not re-fetched when IRCC edits them.
- **One process.** The BM25 index, LLM cooldowns and rate limits live in the Streamlit process's memory and are not shared between processes; restart the app after a re-ingest. No login.
- **Fail-open scope check** and free-tier providers: Gemini's free tier may use submitted text for training, so the UI asks users not to enter personal details (personal-info redaction still runs first).
