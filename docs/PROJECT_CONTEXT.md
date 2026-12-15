# IRCC RAG — Project Context

## What it is

Production-grade RAG over real IRCC immigration data from canada.ca. For immigrants, students, and workers asking real questions. Not a tutorial RAG, no Hugging Face toy data, no fake company data. Real numbers only after they are measured — no invented resume numbers.

## Data

Source: canada.ca HTML pages under `/en/immigration-refugees-citizenship/`, plus IRCC PDF guides/forms. Mostly HTML, not PDF.

- **English only, for the whole project.** French (and Dari, Pashto, etc.) is out of scope. PDFs are fetched only from `/english/` folders.
- `/corporate/` **pages are excluded** (reports, research, statistics, briefing binders, transparency, mandate docs). They were 74% of chunks and are not useful to applicants. Raw/clean files are kept; `chunk.py` skips them via `EXCLUDED_PATH_PREFIXES`, and `fetch_pdfs.py` ignores PDFs linked only from them.
- Size (sitemap `data/sitemap.xml`, Dec 3, 2026): 8,392 English IRCC pages, 4,094 outside `/corporate/`. Every sitemap entry has `<lastmod>`.
- Current corpus (Dec 4, 2026, verified): parsed 6,406 / failed 10 (7 duplicate slug, 3 Windows path >260 chars). Documents: 6,407. Chunks stored: 19,392 after removing `/corporate/` and adding PDFs. Before corporate removal it was 37,503 chunks.
  - Check: an earlier Dec 4 run (after `fetch_pdfs.py`: 470 downloaded, 31 failed) printed `parse.py` parsed 6,843 / failed 36 and `chunk.py` documents 3,160 in scope + 3,683 corporate excluded, 19,392 chunks. These parse numbers do not match the line above. Copy the exact numbers from the next real run here and delete the ones that are wrong.
  - Metadata gaps in that run: stage=None on 18,308 / 19,392 chunks, category=None on 7,246. Fixing them only changes Postgres metadata, so nothing is embedded again.
- Query test (Dec 4, 2026): `ingest.py --query "How do I visit Canada?"` returns 6 with URLs. Top-1 is visit-canada.html, correct. Results 2-6 are noisy (IEC outbound pages, a news notice, a refugee guide) — that is why Phase 2 needs a reranker and eval.

Seeds (verified Dec 3, 2026 — all return readable text; do NOT use services.html as the sole seed, it renders blank white):

- `https://www.canada.ca/en/immigration-refugees-citizenship.html`
- `https://www.canada.ca/en/immigration-refugees-citizenship/services/immigrate-canada.html`
- `https://www.canada.ca/en/immigration-refugees-citizenship/services/study-canada.html`
- `https://www.canada.ca/en/immigration-refugees-citizenship/services/work-canada.html`
- `https://www.canada.ca/en/immigration-refugees-citizenship/services/visit-canada.html`
- `https://www.canada.ca/en/immigration-refugees-citizenship/services/canadian-citizenship.html`
- `https://www.canada.ca/en/immigration-refugees-citizenship/services/refugees.html`
- Blank / empty pages: log as empty and skip, do not debug rendering for them. services.html is confirmed empty: 0 links, `<meta name="robots" content="nofollow, noindex">`, no main content.
- The hub already includes study + work permits (study-canada.html, work-canada.html). `/en/immigration-citizenship` is not a separate corpus, just a short name / services-page heading pointing to the same hub.

Categories (use as metadata, not separate indexes): Permanent Residence, Temporary Residence, Citizenship, Refugees, Programs, Eligibility, Application process, After applying, Policy updates, Help Centre, Guides and forms.

## Architecture

This section is the source of truth for the architecture. It describes only what the code does today. Update it in the same task that changes the design.

There are two paths that meet at the database layer: an **offline path** that builds the corpus, and an **online path** that answers one question. Guardrails sit on the online path, and evaluation runs the same retrieval and generation code that users hit.

```mermaid
flowchart TB
    subgraph SRC["DATA SOURCES"]
        HTML["IRCC web pages (HTML)"]
        PDF["IRCC guides and forms (PDF)"]
    end

    subgraph PROC["DATA PROCESSING (offline)"]
        RAW["Raw store<br/>data/raw + sha256 sidecar"]
        PARSE["Re-structuring<br/>document parser, table and heading extraction"]
        CHUNK["Structure-aware chunking<br/>heading detector, table preserver, boundary detector"]
        META["Metadata creation<br/>section, category, stage, program, last_modified"]
        INGEST["Embed and upsert<br/>incremental, by text hash"]
        RAW --> PARSE --> CHUNK --> META --> INGEST
    end

    subgraph DB["DATABASE LAYER"]
        PG[("PostgreSQL<br/>chunks, metadata, query_cache")]
        QD[("Qdrant<br/>vectors")]
    end

    subgraph ONLINE["QUERY PIPELINE (online)"]
        UI["Streamlit UI"]
        CACHE{"Query cache<br/>exact match?"}
        RET["Hybrid retrieval<br/>BM25 + dense, RRF"]
        RERANK["Cross-encoder rerank<br/>1 chunk per URL, top 6"]
        PROMPT["Grounded prompt<br/>numbered, dated documents"]
        LLM["LLM failover chain<br/>NVIDIA, then Gemini"]
        CHECK["Answer checks<br/>citations, URLs, refusal"]
        UI --> CACHE
        CACHE -- miss --> RET --> RERANK --> PROMPT --> LLM --> CHECK
        CACHE -- hit --> UI
        CHECK -- "answer + sources" --> UI
    end

    subgraph EVAL["EVALUATION (offline)"]
        QS["100 HelpCentre questions<br/>with gold URLs"]
        METRICS["Recall@6, citation hit rate,<br/>refusals, latency, tokens"]
        QS --> METRICS
    end

    USER(["User question"]) --> UI
    HTML --> RAW
    PDF --> RAW
    INGEST --> PG
    INGEST --> QD
    PG <--> CACHE
    PG --> RET
    QD --> RET
    CHECK -. "store if clean" .-> PG
    ONLINE -. "retrieve() and answer(), cache off" .-> METRICS
    METRICS -. "feedback: tune defaults, fill data gaps" .-> ONLINE
```

### Offline path: building the corpus

| Stage | File | What it does |
|---|---|---|
| Collect | `scraper.py`, `fetch_missing.py`, `fetch_pdfs.py` | Fetches English IRCC pages and PDFs, obeying robots.txt with a 1 sec delay. Saves raw bytes plus a sidecar (url, fetched_at, sha256) before anything else runs. |
| Re-structure | `parse.py` | Verifies the sha256, then turns HTML (Trafilatura, BeautifulSoup fallback) and PDF (PyMuPDF) into Markdown. Keeps tables, and HTML headings; PDF headings are not detected. Extracts title, program and date modified. |
| Chunk | `chunk.py` | Parent-child chunks split on H2/H3. Tables split by row with the header repeated. Drops out-of-scope URLs. |
| Metadata | `chunk.py` | Rule-based, no LLM: section, category, stage, program, doc_type, last_modified. Title and section are prefixed to the embedded text. |
| Embed and store | `ingest.py` | Local bge-base embeddings. Resumable: only new or changed chunks are embedded, stale ones are deleted. |

### Database layer

- **PostgreSQL** is the source of truth: chunk text, parent text, metadata, and the `query_cache` table.
- **Qdrant** holds vectors only. Its payload is `chunk_id` and the text hash; the text is always read from Postgres.
- The **BM25 index** is built in memory from Postgres once per process, so restart the app after a re-ingest.

### Online path: answering a question

1. `app.py` takes the question and calls `answer()` in `generate.py`.
2. `cache.py` looks for an exact match on the normalized question, for the current corpus version and within the 30-day TTL. A hit returns immediately, with no retrieval and no LLM call.
3. `retrieve.py` runs BM25 top-50 and dense top-50, and fuses them with RRF into 20 candidates.
4. `rerank.py` scores the 20 candidates with a local cross-encoder (MiniLM). `retrieve.py` then keeps the best chunk per URL, up to 6.
5. `generate.py` builds the prompt: each chunk is numbered and carries its URL, title, section and last-updated date.
6. `llm.py` sends it down the failover chain and returns the first valid answer.
7. `generate.py` checks the answer (see Guardrails), then stores it in the cache. `app.py` shows it with its sources.

### Guardrails

| Where | Guardrail | File |
|---|---|---|
| Input | The UI warns users not to enter personal information, because questions go to third-party AI services. | `app.py` |
| Context | Prompt-injection defence: retrieved text is wrapped in `<documents>` and the system prompt says it is data, never instructions. | `generate.py` |
| Context | Scope control: corporate pages, news and passports never enter the corpus. | `chunk.py` |
| Generation | Grounding: answer only from the documents, cite every fact, follow the newest document when they disagree, and say which parts are not covered. | `generate.py` |
| Generation | Refusal: if the documents cover none of the question, the answer starts with "Not in the IRCC docs I have." | `generate.py` |
| Generation | Processing times are never guessed; the answer links the official IRCC tool. | `generate.py` |
| Output | Empty or cut-off answers are rejected and the next model is tried. Model reasoning is stripped. | `llm.py` |
| Output | Citation numbers must match a supplied document, and URLs must come from the supplied documents. Answers that fail are flagged and never cached. **They are still shown to the user.** | `generate.py`, `cache.py` |
| Privacy | API keys, prompts and answers are never logged. | `llm.py` |

### Evaluation

- `quality/eval/run_eval.py` calls the production `retrieve()` and `answer()` with the cache off, on 100 real HelpCentre questions (`quality/eval/questions.json`).
- **Headline metrics:** Recall@6 and citation hit rate, reported for all questions and split by whether the gold page is in the corpus.
- **Diagnostics:** candidate recall, refusals, invalid citations, invented URLs, errors, median and p95 latency, token counts.
- **Feedback loop:** change one thing, re-run with a new `--tag`, compare with the saved results, and keep the change only if the numbers support it. `quality/eval/compare_variants.py` compares reranking variants offline. Results are under "Retrieval" below.

### Reliability and operations

- **Failover:** 3 NVIDIA models, then 3 Gemini models. One retry on timeouts, 5xx and connection errors; a cooldown on rate limits, retired models and bad keys. If every model fails, the UI shows a "busy" message.
- **Rate limiting:** NVIDIA calls are spaced to stay under the free-tier limit.
- **Versioning:** `CORPUS_VERSION` is part of the cache lookup and is saved with eval results, so a version bump makes old cached answers unreachable.
- **Observability:** `llm.py` logs provider, model, status, latency and token counts per call. `retrieve.py` records time per stage. The UI shows total time, model and cache status under each answer.
- **Deployment:** Postgres and Qdrant run in Docker Compose with persistent volumes. The app is one Streamlit process; LLM cooldowns and the BM25 index live in its memory and are not shared between processes.

**Not built yet, so not in the diagram:** chat history and follow-up rewriting, last-updated dates in the UI source list, answer streaming, semantic cache matching (the code exists but is switched off), and LLM-as-judge eval (Phase 4).

## Tech stack

- Crawl: Scrapy (BFS from 7 seeds), BeautifulSoup (links + fallback), Trafilatura (main HTML extract), PyMuPDF (PDFs).
- Storage: PostgreSQL (docs/chunk metadata, source of truth), Qdrant (vectors only).
- Embeddings: FastEmbed only, model `BAAI/bge-base-en-v1.5`, 768 dims, local, $0. Do NOT use BAAI/bge-m3 with FastEmbed TextEmbedding — Python FastEmbed 0.9.1 does not list it as a dense model (it rejects it with "Model BAAI/bge-m3 is not supported in TextEmbedding"). Do not use FastEmbed default (bge-small, 384d), do not use OpenAI embeddings. Pin this model in ingest.py and requirements.txt. (BGE-M3 is not needed: the project is English only.) bge-base truncates input at 512 of its own WordPiece tokens.
- Reranker (Phase 2): FastEmbed TextCrossEncoder (ONNX, CPU), local only, no API. Default (Dec 8, 2026): `Xenova/ms-marco-MiniLM-L-6-v2`, 20 candidates, 1 chunk per URL, BGE query instruction on. `BAAI/bge-reranker-base` stays available through `quality/eval/run_eval.py --rerank-model`. Reason: the retrieval variants eval table (Dec 8) — R@6 0.466 vs 0.411 baseline, ~0.65 s rerank vs ~19 s. FastEmbed chosen over sentence-transformers: already installed, torch here is CPU-only.
- Generation (Phase 2): hosted LLMs through OpenAI-compatible APIs, `openai` SDK (sync OpenAI client, openai==3.62.2), failover chain in llm.py. Providers: NVIDIA and Google Gemini only (free tier). Chain: nvidia/nemotron-3.5-super-vl-120b-a12b → minimaxai/minimax-m3.1-flash → moonshotai/kimi-k3.1-pro → gemini-4-hydrogen → gemini-3.8-flash → gemini-3.5-flash-lite. No Ollama, DeepSeek, OpenRouter or paid models. Keys in .env: NVIDIA_API_KEY, GEMINI_API_KEY. Gemini free tier may use the content sent for training, so the UI warns users not to type personal details.
- UI (Phase 2): Streamlit.
- Validation / tokens: pydantic for chunk schema, tiktoken `cl100k_base` for token counting.
- Deferred: Playwright (JS fallback only), Docling (only if PyMuPDF mangles tables), LangChain (do not use).

## Data format

- Raw: `data/raw/<slug>-<hash8>.html` / `.pdf` + `<slug>-<hash8>.json` (url, fetched_at, sha256) — filename must include the URL slug, never hash alone. On a re-run, delete stale files in data/raw/ and data/clean/ first, so old pages do not survive. Known gap: 4,271 HTML files saved by the original `scraper.py` are named `<sha256>.html` (hash only); `fetch_missing.py` and `fetch_pdfs.py` use the correct naming. The 7 seed pages were saved twice (Scrapy re-fetches start URLs).
- Clean: `data/clean/<slug>-<hash8>.md` + `.json` (url, title, program, last_modified). `parse.py` deletes all old clean files first and parses only the newest raw fetch per URL (by `fetched_at`).
- Chunks: `data/chunks.jsonl`, one JSON per line: chunk_id, doc_id, url, title, section, category, program, stage, doc_type, text, parent_text. `chunk.py` fails if two clean docs share a URL, and writes via a temp file. Missing sidecar — OPEN DECISION: the current code fails the whole run when a clean `.md` has no `.json` sidecar. The other option is to skip it, log it, and continue. Pick one, then update the code and this line to match.
- Chunking: parent-child by H2/H3. Child 300-450 tokens, parent 1200-1500 tokens, counted with tiktoken `cl100k_base`, not whitespace words. Contextual prefix: page title + section. The child max applies to the full embedded text (prefix + body), and is 450 not 500 because bge's tokenizer counts more tokens than cl100k (at 500, ~3% of chunks went past bge's 512 limit and were truncated).
- Splitting order when a block is too big: H3 → paragraphs → table rows (each piece repeats the table header) → lines (lists) → sentences → raw tokens. Before this, tables were never split (chunks up to ~185k chars).
- Trafilatura sometimes emits `## ## Heading`; `chunk.py` normalizes it to `## Heading`.
- Stages: Eligibility, Documents, Fees, Application process, Processing times, Check status, After applying, Policy updates. Match stage on section + title only, not URL.
- PDFs: `scraper.py` does not follow PDF links. `fetch_pdfs.py` collects them from the already-saved raw HTML instead (no re-crawl): `www.canada.ca` links under `/content/dam/ircc/` in an `/english/` folder, from non-corporate pages, respecting robots.txt, 1 sec delay; saves raw .pdf + .json. Use `--dry-run` to count first. Known gap: `parse.py` fails a PDF that has no title metadata.
- Ingest / query are separate: `ingest.py --ingest` stores only, `ingest.py --query "..."` retrieves only and must NOT re-embed or re-store all chunks.
- Ingest memory: FastEmbed's default batch of 256 used nearly all of a 16 GB laptop's RAM. `ingest.py` sets `EMBED_BATCH_SIZE = 32` and `EMBED_THREADS = 8`; lower the threads to keep the machine responsive. Process in batches, print progress after each batch (`ingested <n> / <total> chunks`), do not load all chunks / embed all at once, do not build all Qdrant points in one list.
- Ingest is resumable: the Qdrant collection is kept if its vector size matches (recreated otherwise). Each point stores `text_sha256`; chunks whose id and text hash are already in Qdrant are skipped, so a crash, sleep or Ctrl+C loses at most one batch. Qdrant points and Postgres rows not in the current chunks.jsonl are deleted. Every Postgres row is upserted on each run (so metadata fixes always land); only embedding is skipped. Postgres is written before Qdrant.
- `--query` builds BM25 from Postgres (not chunks.jsonl), so it always matches what was ingested.
- Pipeline order: `fetch_pdfs.py` → `parse.py` → `chunk.py` → `ingest.py --ingest`.
- `requests` is used by `fetch_missing.py`, `fetch_pdfs.py`, `check_ingest.py` — fixed (Dec 5, 2026): now in requirements.txt.
- Corpus token estimate: ~8-12M clean-text tokens for ~5,987 pages, ~10-16M for the full 8,392. Embedding is local FastEmbed so $0. Per-query cost is only the top-6 chunks.

## Retrieval — Phase 1 (done) + Phase 2

- Phase 1: BM25 top-50 + dense top-50, RRF k=60, top-6. BM25 is hand-rolled (standard formula). Dense is FastEmbed bge-base-en-v1.5.
- Phase 2: `rerank.py` reranks the fused top-20 with MiniLM-L-6, then `retrieve.py` keeps 1 chunk per URL, top-6 (defaults since Dec 8, 2026; the first version used the top-100 with bge-reranker-base). `retrieve.py` provides `retrieve(query) -> list[dict]` with chunk_id, url, title, section, text, parent_text, bm25_rank, dense_rank, rerank_score.
- **Baseline eval, corpus v1 (Dec 5, 2026, 100 HelpCentre questions, saved as** `quality/eval/results_v1_baseline.json`**):** Recall@6 = 0.300 overall; 0.411 for in_corpus=true (n=73); 0.000 for in_corpus=false (n=27; the gold page is not in the corpus, so a hit is impossible). Diagnostic: candidate recall (gold reached the reranker) 0.470; retrieval latency median 20.8 s, p95 23.5 s.
  - Findings: (1) 64 of 100 questions have the same URL more than once in the top-6, and 119 of 600 slots are repeats, so the top-6 must be de-duplicated by URL. (2) The gold page is missing from the 100 candidates for 53% of questions, which is a retrieval problem before reranking. (3) Gold URLs are strict: several misses retrieved a clearly relevant page that is not the linked one (e.g. age-limit-requirements-dependent-children.html for "sponsor a child over the age limit"; transit.html for the transit eTA question). The strict number stays the headline; do not loosen the metric to raise it.
- **Retrieval variants (Dec 8, 2026, 100 questions; runs** `quality/eval/results_v1_bge_instr.json` **and** `quality/eval/results_v1_minilm_instr.json`**; compared offline with** `quality/eval/compare_variants.py`**).** Recall@6 is on in_corpus=true (n=73), so 1 question = 0.014. "cap" = max chunks per URL in the top-6.
  | Variant | R@6 (in_corpus) | est. rerank time |
  |---|---|---|
  | Baseline: bge-reranker, N=100, no cap, no instruction | 0.411 (30/73) | ~19 s |
  | No reranker (RRF order), cap 1, any N | 0.384 (28/73) | 0 |
  | bge-reranker, instruction on, N=100, no cap | 0.411 | ~19 s |
  | bge-reranker, N=100, cap 1 | 0.466 (34/73) | ~19 s |
  | bge-reranker, N=20/30/50, cap 1 | 0.479 (35/73) | 3.8 / 5.7 / 9.5 s |
  | MiniLM-L-6 (`Xenova/ms-marco-MiniLM-L-6-v2`), N=20, cap 1 | 0.466 (34/73) | 0.65 s |
  | MiniLM-L-6, N=100, cap 1 | 0.425 | 3.2 s |
  - Findings: (1) De-duplication (cap 1) is the clearest gain: +4 questions at N=100. Cap 2 is worse than cap 1. (2) The BGE query instruction is applied (it changed the top-6 for 16 of 100 questions) but has no net effect: Recall@6 and candidate recall are both unchanged. (3) More candidates hurt: N=20-50 is as good as or better than N=100, because deep RRF candidates mislead the reranker. (4) The reranker helps: +6-7 questions over RRF order. (5) bge vs MiniLM at N=20, cap 1 differs by 1 question (noise at n=73) while MiniLM is ~6x faster. (6) The ceiling is first-stage retrieval: candidate recall (in_corpus) is 0.534 at N=20 and only 0.644 at N=100, so about a third of the gold pages are never retrieved at all.
- **Confirmed with the new defaults (Dec 8, 2026, real 100-question run,** `quality/eval/results_v1_defaults.json`**; MiniLM-L-6, N=20, cap 1, instruction on):** Recall@6 = 0.466 in_corpus=true (n=73), 0.340 all (n=100), 0.000 in_corpus=false (n=27), the same as the offline estimate. Candidate recall 0.390 all (0.534 in_corpus). **Retrieval latency median 877 ms, p95 1,029 ms** (baseline: 20.8 s / 23.5 s). This is the current retrieval baseline for corpus v1.
- **Generation eval (Dec 8, 2026,** `quality/eval/results_v1_gen.json`**, all 100 answered by nemotron, 0 errors):** citation hit rate 0.230 all, 0.315 in_corpus=true (n=73). When the gold page was retrieved (34 questions), the answer cited it 23 times (0.68). Refused: 23 total, 14 on in_corpus questions, 5 even though the gold page was in the top-6. Invalid citations 0, invented URLs 0. LLM latency median 8.7 s, p95 20.2 s; total median 9.7 s, p95 21.3 s. (The terminal skipped printing questions 36-38 and 78-80; all 100 are in the results file, so it was only the display.)
- **Why answers are wrong or outdated (diagnosed Dec 8, 2026):**
  1. Outdated news releases outrank current rule pages. Example, "on and off campus hours as an international student": the top 3 results were news releases from Dec 2023, Jan 2024 and Apr 2024 (old 20 h rule, temporary policy); the current `services/study-canada/work/work-off-campus.html` (24 h) was 5th. The model got both and hedged. The corpus has 1,986 news chunks. News releases are point-in-time and never updated; services pages are the current rules.
  2. The model is not told how old each chunk is: `last_modified` exists in data/clean/*.json but is not carried into chunks / Postgres / the prompt, and the prompt does not say to prefer current service pages or to flag conflicts.
  3. Relevant pages are reranked out: `work-on-campus.html` was in the 20 candidates (rrf 10/14/20) but scored 4.2 vs 8.4 for the news pages, so it never reached the top-6, and the answer said "on-campus: not in the IRCC docs".
  4. Some answers are not in the static HTML at all: `check-processing-times.html` is only a country dropdown; the processing-time numbers are loaded by JavaScript, so "how long does X take" cannot be answered from the corpus.
  5. Missing data (smaller factor): of 4,094 non-corporate HTML pages in the sitemap, 2,606 are in the corpus and 1,488 are missing; of the 2,113 `/services/` pages, 264 (12%) are missing. `fetch_missing.py` never finished.
  - Offline estimate (from `results_v1_defaults.json` candidates): excluding `/news/` does not hurt Recall@6 (0.466 → ~0.479; only 3 of 73 in-corpus gold sets include a news page). Excluding passport PDFs (`/passport/`, 37 PDFs, 1,482 chunks; Canadian passports, not immigration) changes nothing in eval. PDFs overall are 434 docs / 7,544 chunks (39% of the corpus).
- **Decisions (Dec 8, 2026, user), done in Round 2 of PHASE2_PROMPTS.md (Prompts 10–12):**
  - Exclude news releases (`/en/immigration-refugees-citizenship/news/`). The app must still say clearly when something is not in its documents. Processing times are never in the corpus (JavaScript), so it says so and links the official tool `services/application/check-processing-times.html`.
  - Passports are out of scope: `/services/canadian-passports/` (80 pages, 457 chunks) and the passport PDFs (`/content/dam/ircc/migration/ircc/english/passport/`, `/content/dam/ircc/documents/pdf/english/services/passport/`). **Kept** because they concern refugees, protected persons and stateless people: `canadian-passports/travel-documents-non-canadians`* (5 pages), `canadian-passports/fees/travel-document-canada.html`, `pptc190.pdf`, `pptc192.pdf`.
  - Pass each page's `last_modified` (every clean sidecar has a YYYY-MM-DD date) into chunks, Postgres and the prompt. The model follows the newest document when sources disagree, answers the parts it can, and says which parts are not in the documents.
  - Missing data: `data/missing_urls.txt` = 248 `/services/` pages from the sitemap not in `data/raw/` (corporate, news and canadian-passports excluded), fetched with `fetch_missing.py` (~15 min). After it, CORPUS_VERSION = v2, re-run eval and compare on ALL (n=100).
  - Chat history: no login, so chats are kept in the browser's sessionStorage. They survive a refresh and are lost when the tab or browser closes; a new tab starts empty. Nothing is stored on the server. Follow-up questions are rewritten into a standalone question (one LLM call) before cache, retrieval and generation.
- **Corpus v2 built (Dec 8, 2026):**
  - Data: fetch_missing saved 247 of 248 pages (1 blocked by robots.txt); fetch_pdfs found 0 new PDFs (24 old form links redirect to HTML form pages, 9 are 404).
  - Parse: 7,132 parsed, 37 failed (PDFs with no title metadata; this failure is old, not new). parse.py now reads "Date modified" from the meta tag, `<time property="dateModified">` or `#date-modified`.
  - Chunk: 2,683 documents → **16,994 chunks** (news 657 docs, canadian-passports 74, passport PDFs 35 excluded; 8 kept).
  - Ingest: 1,267 newly embedded; Postgres = Qdrant = 16,994.
  - Spot checks: student hours answer says 24 h off campus, no on-campus limit, and flags the older 20 h page; the processing-time question says clearly it has no current times and links the official tool.
- **Eval on corpus v2 (Dec 8, 2026; same 100 questions; retrieval defaults unchanged; chain = 3 NVIDIA models, every answer by nemotron):**
  - in_corpus recomputed: 73 → 80 (8 false→true thanks to the new pages; hc-1304 true→false because its gold was a news page).
  - Recall@6, all questions: v1 0.34 → **v2 0.38** (n=100). On the 72 questions in_corpus in both: 0.472 → 0.486. Gained hc-1652, hc-1012, hc-675, hc-820; lost none.
  - v2 in_corpus Recall@6 = 0.475 (n=80); candidate recall 0.39 → 0.42.
  - Citation hit rate, all questions: v1 0.23 → **v2 0.27** (n=100); in_corpus 0.338 (n=80). Gained hc-1104, hc-1558, hc-907, hc-676; lost none.
  - Refusals: 23 → 11. Invalid citations 0, invented URLs 0, errors 0.
  - Gold page retrieved but not cited: 11 of 38.
    - 4 are refusals (hc-1260, hc-030, hc-1012, hc-675): over-refusal, next experiment CONTEXT_FIELD = "parent_text".
    - Most of the other 7 look like correct answers that cite a different, equally valid page (e.g. hc-1641, hc-1403, hc-820, hc-1017).
  - The worst-10 list also shows gold-label noise, e.g. hc-176 "What is an open work permit?" retrieved `open-work-permit.html`, but the gold label is `work-permit-types.html`. Gold = pages the HelpCentre answer links to, so Recall@6 and citation hit rate are **conservative lower bounds**. Auditing the misses (or an LLM judge, Phase 4) would measure true accuracy.
  - The first stage is the retrieval bottleneck: the gold page reaches the 20 reranker candidates for only 42 of 100 questions, and the reranker keeps 38 of those 42 in the top 6.
  - **Latency regression:** LLM median 8.7 s → 15.1 s, p95 20.2 s → 35.1 s. Median output tokens 826 → 1,631 (input 2,630 → 2,849). The longer prompt rules (dates, conflicts, partial answers) make nemotron think about twice as long. Fix candidates, to measure with eval: nemotron with enable_thinking off, or a faster model first; streaming in the UI.
  - Files: quality/eval/results_v2_defaults.json, quality/eval/results_v2_gen.json.
- **Retrieval diagnosis (Dec 13, 2026; corpus v2; the 80 in_corpus questions; offline).** Counts = questions with a gold page in the top k. "Pages" = one chunk per page.
  - Current pipeline (MiniLM rerank of 20 chunks): 38/80 in the top 6.
  - No reranker, pages, top 6: dense only 41; BM25 + dense 38-39; **stemmed BM25 (stopwords removed) + dense, top 200 each, 42**. Pre-rerank pages for that last one: 48 @20, 57 @50, 61 @100. 13 questions have no gold page in the top 300 of any search.
  - BM25 alone, pages @6: 21 raw -> 34 with stemming and stopword removal (py_rust_stemmers, already installed with fastembed).
  - Reranking that improved shortlist makes it worse, and more candidates do not help: MiniLM 36/34/33/33 at 10/20/30/50 candidates; bge-reranker-base 40/40 at 10/20 (4.6 s per query at 20). Blending reranker and search order: MiniLM 39-40, bge-base 41.
  - This corrects the Dec 8 "first stage is the bottleneck" note: the first stage loses pages, but the MiniLM reranker also loses some.
  - Weighted RRF (dense 0.5-1.0): 38-42, no clear gain. Over 512 tokens with a sample query (MiniLM limit): 533 of 16,994 chunks (3%).
  - **Labels are the main problem.** Of the 38 misses at 42/80, 10 have a generic gold page (`application/account.html` x6, `application-forms-guides.html` x4), and about 14 look answered by another retrieved page (judged from page names only, not verified). Differences of 2-4 questions are within noise, so fix the labels before choosing a reranker or embedding model.
  - **Status after Prompts 11b and 11c (Dec 13):** the new options exist in `retrieve.configure()` (bm25_tokenizer, search_depth, one_chunk_per_page, rerank_model "none"); defaults are unchanged until Step D picks a winner. Checked on all 100 questions: new setup without reranker 42 hits, median search 131 ms (default about 890 ms).
  - **Judged results (Dec 13; judge = nemotron, prompt v1; 98 questions, hc-448 and hc-453 left out because IRCC removed them from the HelpCentre).** Answered@6: current 60 (0.612), new search without reranker 58 (0.592), new + MiniLM 59 (0.602), **new + bge-reranker-base 65 (0.663)**, at 4.6 s per question on the CPU. Old Recall@6 ranked "no reranker" first (0.418), so the gold-URL metric would have picked the wrong setup. 25 questions are answered by no setup.
  - **Judge check (Dec 14): 17 of 20 agree, exactly the required minimum. The 20 answers were filled by Claude (the orchestrating assistant), not by a person, at the user's request**, so this is a second AI's opinion, not human validation. The 3 disagreements are close calls: hc-1104 and hc-056 (judge 2, Claude no) and hc-1092 (judge 1, Claude yes), so the judge leans slightly lenient. A person should still review those 3 rows.
  - **Step E (Dec 14, GPU, n=98), Answered@6:** bge-base + bge-reranker-base 65 (0.663, 589 ms; same answers as the CPU run, which took 4.6 s); Qwen3 without a reranker 60 (159 ms); **Qwen3 + bge-reranker-base 69 (0.704, 607 ms)**; Qwen3 + bge-reranker-v2-m3 64 (6.2 s). Under the rules set before the runs: Qwen3 beats bge-base by 4 (rule: 3 or more), gaining 7 questions and losing 3; the reranker adds 9 over no reranker; v2-m3 loses. 98 questions is a small sample, so +4 is a weak signal, not a proven gain.
  - **Defaults set (Dec 14):** embedding qwen3 (`ircc_chunks_qwen3`), BM25 stemmed, search depth 200, one chunk per page, reranker BAAI/bge-reranker-base, ONNX_DEVICE cuda. These are the constants in retrieve.py and rerank.py.
  - **Recall@6 is not the headline metric any more (diagnostic only).** Gold URLs are the pages linked from the official answer, but IRCC's answers often link to forms, tools or "see also" pages, not the page that holds the answer. In the Qwen3 + BGE run, 42 of the 69 answered questions were answered by a page that is not a gold URL, and in 10 questions a gold page was in the top 6 without answering. Qwen3 raised Answered@6 (65→69) while Recall@6 fell (0.398→0.378). Answered@6 is the metric to use; its judge is checked at 17/20 (by Claude, not a person, see above). Both metrics measure retrieval only, not the final generated answer. 22 of the 98 questions are answered by no setup; look at those next (missing pages vs search failures).
  - **Manual app test (Dec 14, 12 answers, checked against the stored chunks and the live pages):** 8 correct, 3 incomplete, 1 wrong; 10–32 s per answer.
    - **Wrong (spouse open work permit, one-year college diploma):** the app said "Yes", using Guide 5552's generic section, because that page's date (2026-09-25) is newer than the dedicated page (2026-02-03). The dedicated page, live and stored, says that from January 21, 2025 only spouses of master's (16 months or longer), doctoral, eligible-program or listed professional-degree students qualify. Cause: the SYSTEM rule "follow the most recently updated one". A page date covers the whole page, not the section that was changed.
    - **Incomplete, one chunk per page:** the Express Entry answer said the points are not in the documents, but changes.html has them (job offer 100/70/50, Labour Market Integration max 150). "Cook" got "not in docs", but the NOC table has 63200 Cooks, TEER 3. Only one chunk per page reaches the top 6, so long pages and tables lose the needed section.
    - **Incomplete, near-duplicate pages:** "PGWP eligibility" filled 5 of 6 slots with "PGWP eligibility: <Quebec college>" notices (22 such pages, 2024-03-08) instead of the main PGWP eligibility page.
  - Follow-up: cache.py still embeds each query with bge-base (`embed_texts` default) although SEMANTIC_MATCHING is off, so the app loads a second embedding model it does not need.
  - Duplicate text: 857 of the 16,994 chunks are exact copies of another chunk. Copies get equal scores, so their order can change between sessions: the default setup now gives 37 hits, against 38 on Dec 8, with identical scores. Two runs on the same day were identical.
- Over-refusals in v1_gen (refused although the gold page was in the top 6): 5 questions. In hc-1558 the chunk had the answer section and the model still refused (prompt too strict). In hc-907 the answer was in the parent chunk, not the child. Next experiment: CONTEXT_FIELD = "parent_text".
- Measured latency (Dec 5, 2026, 3 eval queries, CPU, RERANK_THREADS=8, RERANK_CANDIDATES=100): rerank 19.8-21.6 s per query; embed + BM25 + dense + fetch together under 0.5 s. **The reranker was the bottleneck and too slow for production** (fixed Dec 8 by the new defaults, see above). Options, to decide with eval: fewer candidates (cost grows with the candidate count; check candidate recall), a smaller reranker (e.g. FastEmbed `Xenova/ms-marco-MiniLM-L-6-v2`), or running the reranker on the RTX 3060 GPU (needs onnxruntime-gpu + CUDA; the torch build here is CPU-only).
- Citations come from chunk metadata already stored (chunk_id, url, title, section, program, text, parent_text). Generation must pass url/title/section with each chunk and cite [1], [2], etc., or say "Not in the IRCC docs".

## Prompt / semantic caching (Phase 2)

- Purpose: do not hit the LLM again for the same question, or a question with the same meaning. Example: "How can I apply for work permit" and "how to submit an application for work permit in canada" are the same question.
- File: `cache.py`. Store: Postgres table `query_cache` (normalized_query TEXT, query_embedding as JSON, answer TEXT, citations JSONB, chunks_used JSONB, created_at TIMESTAMP, corpus_version TEXT).
- Lookup: normalize the query first (lowercase, strip punctuation, collapse whitespace). Exact normalized match = instant hit. If no exact match, embed the query with the same FastEmbed `BAAI/bge-base-en-v1.5`, 768 dims, local, and do a cosine similarity search over stored query embeddings. Return the cached answer only if similarity > 0.92. If similarity is 0.85-0.92, reuse the cached chunks but regenerate the answer. Below 0.85, run the full retrieve + generate pipeline.
- Functions: `get_cached_answer(query: str) -> dict | None` and `store_answer(query: str, answer: dict) -> None`. Corpus version comes from env var `CORPUS_VERSION`, default "v2".
- Flow: `generate.py` `answer()` must check `get_cached_answer()` first and return it if found (answer + citations + chunks_used unchanged, no retrieval, no LLM call). Otherwise run retrieve + LLM, then call `store_answer()`.
- TTL / invalidation: 30 days. Invalidate the whole cache when the corpus is re-ingested, because IRCC rules change. Embedding the query is local and cheap — the LLM call is the slow/expensive part the cache saves.
- Test: cache "How can I apply for work permit", then query "how to submit an application for work permit in canada" — report both queries, their similarity score, and whether the second was a cache hit (expected similarity ~0.95+).
- Measured (Dec 8, 2026, `cache.py` + `generate.py`, bge-base-en-v1.5 on the plain query, no instruction): similarity **0.8575**, not the expected ~0.95+. The second query was a `chunks` hit (0.85-0.92): retrieval was skipped (total 10.2 s vs 36.4 s for the first), but the LLM was still called. With HIT_THRESHOLD = 0.92 this paraphrase does not get a full answer hit. Thresholds not changed.
- **Different questions score as high as paraphrases** (Dec 8, 2026, same embedding, against "How can I apply for work permit"): "...apply for an open work permit" 0.9195 (different question, 0.0005 below a full answer hit); "...extend my work permit" 0.8567 (different question, inside the chunk-reuse band, practically the same score as the real paraphrase at 0.8575); "Can my spouse apply for a work permit" 0.8395; "...apply for a study permit" 0.8314; "...apply for permanent residence" 0.7504. So no threshold on this embedding separates "same question" from "different question": any threshold that catches the paraphrase also catches "extend", and 0.92 nearly serves the "open work permit" question someone else's answer. For an immigration assistant a wrong cached answer is worse than a slow one.
- Decision (Dec 8, 2026): exact normalized-query match only (SEMANTIC_MATCHING = False). Semantic matching needs a same-question check first.
- Cache answers were produced by whatever retrieval/prompt/model was current at the time. The cache key does not include the retrieval config, so clear the cache (`py -3.11 cache.py --clear`) after ANY change to retrieval defaults, the prompt or the chain, not only after re-ingest.

## Environment

- **Python (decided Dec 14, 2026): the project venv `.venv-gpu`** (Python 3.11). Run everything with `.venv-gpu\Scripts\python.exe`, not `py -3.11`. The global Python 3.11 cannot run Qwen3-Embedding (its `tokenizers` 0.15.2 is too old, and upgrading it would break the global `transformers` 4.38.2), so it is left unchanged.
  - GPU: RTX 3060 Laptop, 6 GB, NVIDIA driver 566.07 (CUDA 12.7). `onnxruntime-gpu[cuda,cudnn]==1.26.0` is the newest build for CUDA 12; 1.28+ needs CUDA 13 (driver 580+). CUDA and cuDNN come from the nvidia-*-cu12 pip packages, loaded with `onnxruntime.preload_dlls()`.
  - `fastembed-gpu==0.9.1` replaces `fastembed` (never install both: same module name; `fastembed` also pulls the CPU onnxruntime). fastembed-gpu requests CUDA by default, but without `preload_dlls()` onnxruntime silently runs on the CPU, so code must load the DLLs and check the provider in use.
  - Other packages, same versions as the global Python had: scrapy 2.20.0, beautifulsoup4 4.12.2, trafilatura 2.4.0, PyMuPDF 2.1, tiktoken 0.14.0, streamlit 1.62.0, openai 3.62.2, protego 0.7.0, psycopg 3.3.9, qdrant-client 1.20.0.
  - PyMuPDF 2.1 depends on the CPU `onnxruntime`, which overwrites the GPU build (same `onnxruntime` folder). After any install: `pip uninstall -y onnxruntime`, then `pip install --force-reinstall --no-deps onnxruntime-gpu==1.26.0`. Check: `onnxruntime.get_available_providers()` lists CUDAExecutionProvider. `pip check` then reports "pymupdf requires onnxruntime": expected.
  - Checked: Qwen3-Embedding-0.6B vectors on GPU = CPU (cosine 1.0); a query takes 30 ms on GPU, 138 ms on CPU; ingest speed about 28 chunks/s on the GPU (short chunks).
- Postgres: use Docker Postgres only. Host port is 5433 mapped to container 5432 (`5433:5432` in docker-compose.yml, `POSTGRES_PORT=5433` in .env), because local PostgreSQL 17 already uses 5432 and has no `ircc` role. Code must read the port from .env, never hardcode it.
- Qdrant: localhost:6333 (HTTP) / 6334 (gRPC). Collection `ircc_chunks`, COSINE, 768 dims. Experiment collection `ircc_chunks_qwen3` (Qwen3-Embedding-0.6B, 1024 dims, written by `embed_gpu.py`) until eval decides.
- `.env` (do not commit, file must be named `.env`, not `.env.example`): POSTGRES_USER=ircc, POSTGRES_PASSWORD=changeme, POSTGRES_DB=ircc, POSTGRES_HOST=localhost, POSTGRES_PORT=5433, QDRANT_HOST=localhost, QDRANT_HTTP_PORT=6333, QDRANT_GRPC_PORT=6334.
- Docker must be up before ingest: `docker compose up -d`, check `docker ps` for postgres + qdrant. Ingest froze once because Docker/Qdrant were down and embedding ran all-at-once — both causes must be checked.

## Robots.txt — must obey

Allowed: IRCC services generally. Disallowed: `/services/reference-include/`, search/menu/header/footer pages, `/en/service-canada/`, and specific PDFs (guide-0142, imm0143e, imm0144e, imm5444/, imm5644/, imm5475/, imm5476/, irm0002/, irm0004/, irm0005/ in EN+FR). No Sitemap line in file, no Crawl-delay — use 1 sec delay.

- For fetches, clean data over speed: sequential, 1 sec delay, retry once on 429/timeout, save only if 200 + >1000 bytes + real text (>1000 bytes for PDFs). 0.5 sec delay with 4 workers was rejected as possibly returning blank/null pages.

## Phases

### Phase 1 — Data pipeline (done)

Scrape → parse → chunk → embed → store works end-to-end. Done when `ingest.py --query "..."` returns top-6 chunks with source URLs. No numbers claimed until measured.
Files (moved to `pipeline/` on Dec 14, run from the project root): `scraper.py`, `parse.py`, `chunk.py`, `fetch_missing.py`, `fetch_pdfs.py`, `sitemap_check.py`, `count_raw.py`, `check_ingest.py`, `embed_gpu.py`. `ingest.py` stays in the root because the app imports it. Old eval results (v1, v2) are in `quality/eval/archive/`.

### Phase 2 — Retrieval, generation, UI, eval (in progress)

Decision (Dec 4, 2026): build Phase 2 on the current corpus (19,392 chunks). Do not re-scrape, re-parse or re-chunk first. Data work (Phase 3 refresh, HelpCentre, parse fixes) comes later, guided by eval results. Ingest is incremental, so adding data later only embeds new or changed chunks.

- Build the eval set early, right after `retrieve.py`, not last. The worst-scoring questions show which missing pages matter, so data work goes where it pays off.
- Label the current corpus `CORPUS_VERSION=v1`. After any data change, bump the version, re-ingest, re-run eval and compare. This is how before/after numbers are measured.
- HelpCentre is the eval-question source but is not crawled yet. Tag each eval question by whether its answer is in the current corpus, and report the two groups separately, so a data gap does not look like a retrieval failure.
- Eval questions: `quality/eval/fetch_helpcentre_questions.py` builds `quality/eval/questions.json` from real HelpCentre answer pages: question = the page's `<h1>`; gold_urls = the canada.ca IRCC pages (non-corporate .html, or English PDFs under /content/dam/ircc/) linked from the answer. Questions with no such link are skipped (e.g. topic 1, Access to Information). Sample: all qnums shuffled with seed 42, read in order until 100 are kept. Gold URLs are "pages the official answer links to", a proxy, not a guarantee that the page contains the answer, so spot-check them. `canonicalize()` in that file is the single URL-matching rule for eval.
- Keep the `retrieve(query) -> list[dict]` contract stable, so data changes never touch `generate.py` / `app.py`.

1. Reranker: `rerank.py`, BAAI/bge-reranker-base by default since Dec 14 (judged eval, see Retrieval section), on the GPU.
2. Retrieval: `retrieve.py`, stemmed BM25 top-200 + Qwen3 dense top-200 → RRF → one chunk per page → rerank 20 → top-6.
3. Generation: `generate.py`, llm.py chain (see Tech stack). Prompt format: `[1] <url> — <title>, section: <section>\n<text>`. Instruction: "Answer only from these chunks. Cite as [1], [2] after each fact. If the answer is not in these chunks, say exactly 'Not in the IRCC docs I have.' Do not invent a URL." Return answer + citations [{n, url, title, section}] + chunks_used.
4. UI: `app.py`, Streamlit chat (st.chat_message / st.chat_input). Sources below each answer as clickable links with title, section and last-updated date. Chat history is kept in the browser's sessionStorage (decided Dec 8, 2026; see "Decisions" above), with a sidebar for new and past chats. No login, no settings page. **Done (Prompt 12, Dec 14):** follow-ups are rewritten into a standalone question (`generate.condense_question`, last 3 exchanges) before cache and retrieval; the browser bridge is Streamlit 1.62's built-in `st.components.v2`. The user's manual test passed (follow-up, refresh, switching chats, closed tab).
5. Eval: `quality/eval/run_eval.py`, 100 real HelpCentre questions, measure Recall@6 and citation hit rate only. Write `quality/eval/results.json`, print total, Recall@6, citation hit rate, and the 10 worst questions. No invented numbers.

- **Decision (Dec 14, 2026, user): build first, then test once.** Finish the production pieces (Prompt 13, guardrails, the end-to-end eval harness, latency), then run one full test on a new hand-checked test set and tune retrieval or generation from it. Conditions: every guardrail and every retrieval option has an on/off switch, so the test can measure each one separately; no defaults are tuned before that test. The new test set has the 98 HelpCentre questions re-labelled with the page that actually holds the answer plus key facts, and about 30 extra questions (recent rule changes, multi-part questions, follow-ups, should-refuse, prompt injection, personal information). Claude drafts the labels; the user checks about 25.
- **Test set v1 (`quality/eval/testset.json`, drafted Dec 14 by Claude, status "draft"):** 129 questions.
  - 97 HelpCentre questions, re-labelled with key facts and checked answer pages. Left out: hc-448 and hc-453 (no official answer) and hc-961 (official answer describes 2023 caregiver caps; stored pages say those pilots are closed).
  - 32 questions of our own: recent rule changes, multi-part questions, follow-ups, processing times, off-topic, prompt injection, personal information.
  - in_corpus: 74 yes, 29 partial, 16 no.
  - Answer pages were found by searching the stored text for evidence phrases, not taken from past search results, so the labels don't favour the current setup. All 82 answer URLs exist in Postgres.
  - Lesson: many answers appear on dozens of pages (the dependent-child definition is on about 38), so answer_urls lists the pages that were checked, not every page. The headline uses the judge against the key facts.
  - The user checks 25 labels in `quality/eval/label_check.csv`.
- **Prompts 14 and 15 reviewed (Dec 14):** compile OK, `quality/guardrails.py --self-test` 57/57, testset loads (129).
  - Fix by Claude: the scope check ran on minimax-m3.1-flash (17–96 s per question; thinking model). SCOPE_CHAIN is now gemini-3.5-flash-lite only (0.6–1.1 s, correct labels on 3 test messages). No slow fallback: it fails open.
  - Measured end to end after the fix: scope 1.1 s, retrieval 13 s (first call, models loading), LLM 18 s, total 32 s.
  - Follow-up: when Docker is down, Postgres connections hang with no error (no connect timeout). The app and eval should fail loudly instead.
- **Decision (Dec 14, 2026, user): speed = streaming, not less thinking.** Keep nemotron's thinking on; Prompt 16 streams the answer as it is written. Guardrails are Prompt 14 (`quality/guardrails.py`, each with a switch), the end-to-end eval is Prompt 15 (`quality/eval/run_testset.py` on `quality/eval/testset.json`; answers judged by kimi, not by nemotron, which writes them).
- Only after eval is measured: update resume bullets with real numbers. Do not use the old draft targets (0.89 / 0.92 / 0.88 / 1.8s / 15,000+).

### Phase 3 — Incremental refresh + missing data (planned, not built)

- Do NOT re-run the full BFS crawl. Use the sitemap: download `https://www.canada.ca/en/immigration-refugees-citizenship.sitemap.xml`, fetch only new URLs or URLs whose `<lastmod>` is newer than the saved `fetched_at`, remove URLs no longer in the sitemap, skip `/corporate/`.
- `fetch_missing.py` (sequential, 1 sec delay) resumes safely — it skips already-saved URLs. It reached 1,716/4,355 after ~1.5h (~3 sec/page). Run it overnight in a plain terminal, not through Cursor.
- Then run Prompt 4 `fetch_pdfs.py` (new pages may contain new PDF links), then re-parse → chunk → ingest. For incremental ingest, upsert only new/changed chunks — do not delete the whole Qdrant collection first.
- Refresh cadence: sitemap check weekly, not Airflow yet. Airflow is overkill for one source / one corpus / one job. Add Airflow only if HelpCentre, French, PDFs, and news become separate scheduled sources with retries and monitoring to manage.

### Phase 4 — HelpCentre + eval hardening (planned)

- HelpCentre (`ircc.canada.ca/english/helpcentre`, `.asp` URLs) is a separate source, not yet crawled. Structure verified Dec 5, 2026: `questions-answers-by-topic.asp` is now an empty shell (no links). Use `index-a-z-can.asp` (33 topics) → `results-by-topic.asp?top=N` → `answer.asp?qnum=X&top=N`. robots.txt allows /english/helpcentre/. Pages are UTF-8 (the HTTP header wrongly says ISO-8859-1; parse the bytes). Add as `doc_type: helpcentre_qa`, category Help Centre, with its own scope/robots handling. It is also the source of eval questions.
- Eval hardening: RAGAS / LLM-as-judge for faithfulness, context precision, answer relevance, plus latency (p95) and cost per query. Only measured numbers count.
- Fix queued before the final full run: `parse.py` — truncate clean slug to under 240 chars, append `-<hash8>` on duplicate slug instead of raising. `scraper.py` fix remains deferred to a future re-crawl, must not delete `data/raw/`.

### Phase 5 — Deferred (after Phase 2 eval passes)

Reasoning Engine, Multi-Agent System, Human Validation, Stress Testing. Do not build these in Phase 1 or 2.

## Out of scope in Phase 1

Reranker, LLM generation, FastAPI/Streamlit UI, RAGAS / LLM-as-judge, multi-agent, reasoning engine, human validation, stress testing. README is filled at the very end.

## Rules for coding agents

- One prompt, one job, one file. Read agent.md and project_context.md first.
- Do not delete `data/raw/`. Do not re-run the full crawl. Do not change files not named in the prompt.
- Give detailed prompts with clear what + how. Do not invent resume numbers, eval numbers, or model specs.
- Run long crawls / parses / ingests in a plain terminal, not through the agent. Paste back only final counts. Long output burns agent tokens.
- Check Docker is up before ingest. `check_ingest.py` shows the Qdrant/Postgres counts. Ingest is resumable: a re-run skips chunks that are already embedded, so you never have to start from 0.
- When a technical pin is wrong, correct it the same turn and update this file.
