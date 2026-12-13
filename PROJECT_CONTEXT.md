# IRCC RAG — Project Context

## What it is
Production-grade RAG over real IRCC immigration data from canada.ca. For immigrants, students, and workers asking real questions. Not a tutorial RAG, no Hugging Face toy data, no fake company data. Real numbers only after they are measured — no invented resume numbers.

## Data
Source: canada.ca HTML pages under `/en/immigration-refugees-citizenship/`, plus IRCC PDF guides/forms. Mostly HTML, not PDF.
- **English only, for the whole project.** French (and Dari, Pashto, etc.) is out of scope. PDFs are fetched only from `/english/` folders.
- **`/corporate/` pages are excluded** (reports, research, statistics, briefing binders, transparency, mandate docs). They were 74% of chunks and are not useful to applicants. Raw/clean files are kept; `chunk.py` skips them via `EXCLUDED_PATH_PREFIXES`, and `fetch_pdfs.py` ignores PDFs linked only from them.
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

## Architecture — follow the Data Processing diagram
- Reference file: `system_architecture_diagram.png` in the project root. This is the architecture screenshot the user provided — the same diagram described below. Coding agents must read it before changing the architecture.
- Diagram: Data Sources (Documents, Code, Spreadsheets, Images) → Re-structuring Data (Document Parser, Structure Analyzer) → Structure-Aware Chunking (Table Preserver, Heading Detector, Boundary Detector) → Metadata Creation (Summary Generator, Keyword Extractor, Question Generator) → Database Layer (Vector Store + Relational Database).
- Follow the diagram, especially the Data Processing part (Re-structuring, Structure-Aware Chunking, Metadata Creation). Phase 1 is that Data Processing part + Database Layer.
Deferred from that diagram: Reasoning Engine, Multi-Agent System, Human Validation, Stress Testing — Phase 4+, only after Phase 2 eval passes. For v1, use citations + "Not in the IRCC docs" refusal instead of human validation.

## Tech stack
- Crawl: Scrapy (BFS from 7 seeds), BeautifulSoup (links + fallback), Trafilatura (main HTML extract), PyMuPDF (PDFs).
- Storage: PostgreSQL (docs/chunk metadata, source of truth), Qdrant (vectors only).
- Embeddings: FastEmbed only, model `BAAI/bge-base-en-v1.5`, 768 dims, local, $0. Do NOT use BAAI/bge-m3 with FastEmbed TextEmbedding — Python FastEmbed 0.9.1 does not list it as a dense model (it rejects it with "Model BAAI/bge-m3 is not supported in TextEmbedding"). Do not use FastEmbed default (bge-small, 384d), do not use OpenAI embeddings. Pin this model in ingest.py and requirements.txt. (BGE-M3 is not needed: the project is English only.) bge-base truncates input at 512 of its own WordPiece tokens.
- Reranker (Phase 2): FastEmbed TextCrossEncoder (ONNX, CPU), local only, no API. Default (Dec 8, 2026): `Xenova/ms-marco-MiniLM-L-6-v2`, 20 candidates, 1 chunk per URL, BGE query instruction on. `BAAI/bge-reranker-base` stays available through `eval/run_eval.py --rerank-model`. Reason: the retrieval variants eval table (Dec 8) — R@6 0.466 vs 0.411 baseline, ~0.65 s rerank vs ~19 s. FastEmbed chosen over sentence-transformers: already installed, torch here is CPU-only.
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
- Phase 2: `rerank.py` reranks the fused top-100 to top-6 with bge-reranker-base. `retrieve.py` provides `retrieve(query) -> list[dict]` with chunk_id, url, title, section, text, parent_text, bm25_rank, dense_rank, rerank_score.
- **Baseline eval, corpus v1 (Dec 5, 2026, 100 HelpCentre questions, saved as `eval/results_v1_baseline.json`):** Recall@6 = 0.300 overall; 0.411 for in_corpus=true (n=73); 0.000 for in_corpus=false (n=27; the gold page is not in the corpus, so a hit is impossible). Diagnostic: candidate recall (gold reached the reranker) 0.470; retrieval latency median 20.8 s, p95 23.5 s.
  - Findings: (1) 64 of 100 questions have the same URL more than once in the top-6, and 119 of 600 slots are repeats, so the top-6 must be de-duplicated by URL. (2) The gold page is missing from the 100 candidates for 53% of questions, which is a retrieval problem before reranking. (3) Gold URLs are strict: several misses retrieved a clearly relevant page that is not the linked one (e.g. age-limit-requirements-dependent-children.html for "sponsor a child over the age limit"; transit.html for the transit eTA question). The strict number stays the headline; do not loosen the metric to raise it.
- **Retrieval variants (Dec 8, 2026, 100 questions; runs `eval/results_v1_bge_instr.json` and `eval/results_v1_minilm_instr.json`; compared offline with `eval/compare_variants.py`).** Recall@6 is on in_corpus=true (n=73), so 1 question = 0.014. "cap" = max chunks per URL in the top-6.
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
- **Confirmed with the new defaults (Dec 8, 2026, real 100-question run, `eval/results_v1_defaults.json`; MiniLM-L-6, N=20, cap 1, instruction on):** Recall@6 = 0.466 in_corpus=true (n=73), 0.340 all (n=100), 0.000 in_corpus=false (n=27), the same as the offline estimate. Candidate recall 0.390 all (0.534 in_corpus). **Retrieval latency median 877 ms, p95 1,029 ms** (baseline: 20.8 s / 23.5 s). This is the current retrieval baseline for corpus v1.
- **Generation eval (Dec 8, 2026, `eval/results_v1_gen.json`, all 100 answered by nemotron, 0 errors):** citation hit rate 0.230 all, 0.315 in_corpus=true (n=73). When the gold page was retrieved (34 questions), the answer cited it 23 times (0.68). Refused: 23 total, 14 on in_corpus questions, 5 even though the gold page was in the top-6. Invalid citations 0, invented URLs 0. LLM latency median 8.7 s, p95 20.2 s; total median 9.7 s, p95 21.3 s. (The terminal skipped printing questions 36-38 and 78-80; all 100 are in the results file, so it was only the display.)
- **Why answers are wrong or outdated (diagnosed Dec 8, 2026):**
  1. Outdated news releases outrank current rule pages. Example, "on and off campus hours as an international student": the top 3 results were news releases from Dec 2023, Jan 2024 and Apr 2024 (old 20 h rule, temporary policy); the current `services/study-canada/work/work-off-campus.html` (24 h) was 5th. The model got both and hedged. The corpus has 1,986 news chunks. News releases are point-in-time and never updated; services pages are the current rules.
  2. The model is not told how old each chunk is: `last_modified` exists in data/clean/*.json but is not carried into chunks / Postgres / the prompt, and the prompt does not say to prefer current service pages or to flag conflicts.
  3. Relevant pages are reranked out: `work-on-campus.html` was in the 20 candidates (rrf 10/14/20) but scored 4.2 vs 8.4 for the news pages, so it never reached the top-6, and the answer said "on-campus: not in the IRCC docs".
  4. Some answers are not in the static HTML at all: `check-processing-times.html` is only a country dropdown; the processing-time numbers are loaded by JavaScript, so "how long does X take" cannot be answered from the corpus.
  5. Missing data (smaller factor): of 4,094 non-corporate HTML pages in the sitemap, 2,606 are in the corpus and 1,488 are missing; of the 2,113 `/services/` pages, 264 (12%) are missing. `fetch_missing.py` never finished.
  - Offline estimate (from `results_v1_defaults.json` candidates): excluding `/news/` does not hurt Recall@6 (0.466 → ~0.479; only 3 of 73 in-corpus gold sets include a news page). Excluding passport PDFs (`/passport/`, 37 PDFs, 1,482 chunks; Canadian passports, not immigration) changes nothing in eval. PDFs overall are 434 docs / 7,544 chunks (39% of the corpus).
- **Decisions (Dec 8, 2026, user), done in Round 2 of PHASE2_PROMPTS.md (Prompts 10–12):**
  - Exclude news releases (`/en/immigration-refugees-citizenship/news/`). The app must still say clearly when something is not in its documents. Processing times are never in the corpus (JavaScript), so it says so and links the official tool `services/application/check-processing-times.html`.
  - Passports are out of scope: `/services/canadian-passports/` (80 pages, 457 chunks) and the passport PDFs (`/content/dam/ircc/migration/ircc/english/passport/`, `/content/dam/ircc/documents/pdf/english/services/passport/`). **Kept** because they concern refugees, protected persons and stateless people: `canadian-passports/travel-documents-non-canadians*` (5 pages), `canadian-passports/fees/travel-document-canada.html`, `pptc190.pdf`, `pptc192.pdf`.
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
  - Files: eval/results_v2_defaults.json, eval/results_v2_gen.json.
- Over-refusals in v1_gen (refused although the gold page was in the top 6): 5 questions. In hc-1558 the chunk had the answer section and the model still refused (prompt too strict). In hc-907 the answer was in the parent chunk, not the child. Next experiment: CONTEXT_FIELD = "parent_text".
- Measured latency (Dec 5, 2026, 3 eval queries, CPU, RERANK_THREADS=8, RERANK_CANDIDATES=100): rerank 19.8-21.6 s per query; embed + BM25 + dense + fetch together under 0.5 s. **The reranker was the bottleneck and too slow for production** (fixed Dec 8 by the new defaults, see above). Options, to decide with eval: fewer candidates (cost grows with the candidate count; check candidate recall), a smaller reranker (e.g. FastEmbed `Xenova/ms-marco-MiniLM-L-6-v2`), or running the reranker on the RTX 3060 GPU (needs onnxruntime-gpu + CUDA; the torch build here is CPU-only).
- Citations come from chunk metadata already stored (chunk_id, url, title, section, program, text, parent_text). Generation must pass url/title/section with each chunk and cite [1], [2], etc., or say "Not in the IRCC docs".

## Prompt / semantic caching (Phase 2)
- Purpose: do not hit the LLM again for the same question, or a question with the same meaning. Example: "How can I apply for work permit" and "how to submit an application for work permit in canada" are the same question.
- File: `cache.py`. Store: Postgres table `query_cache` (normalized_query TEXT, query_embedding as JSON, answer TEXT, citations JSONB, chunks_used JSONB, created_at TIMESTAMP, corpus_version TEXT).
- Lookup: normalize the query first (lowercase, strip punctuation, collapse whitespace). Exact normalized match = instant hit. If no exact match, embed the query with the same FastEmbed `BAAI/bge-base-en-v1.5`, 768 dims, local, and do a cosine similarity search over stored query embeddings. Return the cached answer only if similarity > 0.92. If similarity is 0.85-0.92, reuse the cached chunks but regenerate the answer. Below 0.85, run the full retrieve + generate pipeline.
- Functions: `get_cached_answer(query: str) -> dict | None` and `store_answer(query: str, answer: dict) -> None`. Corpus version comes from env var `CORPUS_VERSION`, default "v1".
- Flow: `generate.py` `answer()` must check `get_cached_answer()` first and return it if found (answer + citations + chunks_used unchanged, no retrieval, no LLM call). Otherwise run retrieve + LLM, then call `store_answer()`.
- TTL / invalidation: 30 days. Invalidate the whole cache when the corpus is re-ingested, because IRCC rules change. Embedding the query is local and cheap — the LLM call is the slow/expensive part the cache saves.
- Test: cache "How can I apply for work permit", then query "how to submit an application for work permit in canada" — report both queries, their similarity score, and whether the second was a cache hit (expected similarity ~0.95+).
- Measured (Dec 8, 2026, `cache.py` + `generate.py`, bge-base-en-v1.5 on the plain query, no instruction): similarity **0.8575**, not the expected ~0.95+. The second query was a `chunks` hit (0.85-0.92): retrieval was skipped (total 10.2 s vs 36.4 s for the first), but the LLM was still called. With HIT_THRESHOLD = 0.92 this paraphrase does not get a full answer hit. Thresholds not changed.
- **Different questions score as high as paraphrases** (Dec 8, 2026, same embedding, against "How can I apply for work permit"): "...apply for an open work permit" 0.9195 (different question, 0.0005 below a full answer hit); "...extend my work permit" 0.8567 (different question, inside the chunk-reuse band, practically the same score as the real paraphrase at 0.8575); "Can my spouse apply for a work permit" 0.8395; "...apply for a study permit" 0.8314; "...apply for permanent residence" 0.7504. So no threshold on this embedding separates "same question" from "different question": any threshold that catches the paraphrase also catches "extend", and 0.92 nearly serves the "open work permit" question someone else's answer. For an immigration assistant a wrong cached answer is worse than a slow one.
- Decision (Dec 8, 2026): exact normalized-query match only (SEMANTIC_MATCHING = False). Semantic matching needs a same-question check first.
- Cache answers were produced by whatever retrieval/prompt/model was current at the time. The cache key does not include the retrieval config, so clear the cache (`py -3.11 cache.py --clear`) after ANY change to retrieval defaults, the prompt or the chain, not only after re-ingest.

## Environment
- Postgres: use Docker Postgres only. Host port is 5433 mapped to container 5432 (`5433:5432` in docker-compose.yml, `POSTGRES_PORT=5433` in .env), because local PostgreSQL 17 already uses 5432 and has no `ircc` role. Code must read the port from .env, never hardcode it.
- Qdrant: localhost:6333 (HTTP) / 6334 (gRPC). Collection `ircc_chunks`, COSINE, 768 dims.
- `.env` (do not commit, file must be named `.env`, not `.env.example`): POSTGRES_USER=ircc, POSTGRES_PASSWORD=changeme, POSTGRES_DB=ircc, POSTGRES_HOST=localhost, POSTGRES_PORT=5433, QDRANT_HOST=localhost, QDRANT_HTTP_PORT=6333, QDRANT_GRPC_PORT=6334.
- Docker must be up before ingest: `docker compose up -d`, check `docker ps` for postgres + qdrant. Ingest froze once because Docker/Qdrant were down and embedding ran all-at-once — both causes must be checked.

## Robots.txt — must obey
Allowed: IRCC services generally. Disallowed: `/services/reference-include/`, search/menu/header/footer pages, `/en/service-canada/`, and specific PDFs (guide-0142, imm0143e, imm0144e, imm5444/, imm5644/, imm5475/, imm5476/, irm0002/, irm0004/, irm0005/ in EN+FR). No Sitemap line in file, no Crawl-delay — use 1 sec delay.
- For fetches, clean data over speed: sequential, 1 sec delay, retry once on 429/timeout, save only if 200 + >1000 bytes + real text (>1000 bytes for PDFs). 0.5 sec delay with 4 workers was rejected as possibly returning blank/null pages.

## Phases

### Phase 1 — Data pipeline (done)
Scrape → parse → chunk → embed → store works end-to-end. Done when `ingest.py --query "..."` returns top-6 chunks with source URLs. No numbers claimed until measured.
Files: `scraper.py`, `parse.py`, `chunk.py`, `ingest.py`, `fetch_missing.py`, `fetch_pdfs.py`, `sitemap_check.py`, `count_raw.py`, `check_ingest.py`.

### Phase 2 — Retrieval, generation, UI, eval (in progress)
Decision (Dec 4, 2026): build Phase 2 on the current corpus (19,392 chunks). Do not re-scrape, re-parse or re-chunk first. Data work (Phase 3 refresh, HelpCentre, parse fixes) comes later, guided by eval results. Ingest is incremental, so adding data later only embeds new or changed chunks.
- Build the eval set early, right after `retrieve.py`, not last. The worst-scoring questions show which missing pages matter, so data work goes where it pays off.
- Label the current corpus `CORPUS_VERSION=v1`. After any data change, bump the version, re-ingest, re-run eval and compare. This is how before/after numbers are measured.
- HelpCentre is the eval-question source but is not crawled yet. Tag each eval question by whether its answer is in the current corpus, and report the two groups separately, so a data gap does not look like a retrieval failure.
- Eval questions: `eval/fetch_helpcentre_questions.py` builds `eval/questions.json` from real HelpCentre answer pages: question = the page's `<h1>`; gold_urls = the canada.ca IRCC pages (non-corporate .html, or English PDFs under /content/dam/ircc/) linked from the answer. Questions with no such link are skipped (e.g. topic 1, Access to Information). Sample: all qnums shuffled with seed 42, read in order until 100 are kept. Gold URLs are "pages the official answer links to", a proxy, not a guarantee that the page contains the answer, so spot-check them. `canonicalize()` in that file is the single URL-matching rule for eval.
- Keep the `retrieve(query) -> list[dict]` contract stable, so data changes never touch `generate.py` / `app.py`.

1. Reranker: `rerank.py`, bge-reranker-base, local only.
2. Retrieval: `retrieve.py`, hybrid top-50+top-50 → RRF → rerank to top-6.
3. Generation: `generate.py`, llm.py chain (see Tech stack). Prompt format: `[1] <url> — <title>, section: <section>\n<text>`. Instruction: "Answer only from these chunks. Cite as [1], [2] after each fact. If the answer is not in these chunks, say exactly 'Not in the IRCC docs I have.' Do not invent a URL." Return answer + citations [{n, url, title, section}] + chunks_used.
4. UI: `app.py`, Streamlit chat (st.chat_message / st.chat_input). Sources below each answer as clickable links with title, section and last-updated date. Chat history is kept in the browser's sessionStorage (decided Dec 8, 2026; see "Decisions" above), with a sidebar for new and past chats. No login, no settings page.
5. Eval: `eval/run_eval.py`, 100 real HelpCentre questions, measure Recall@6 and citation hit rate only. Write `eval/results.json`, print total, Recall@6, citation hit rate, and the 10 worst questions. No invented numbers.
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
