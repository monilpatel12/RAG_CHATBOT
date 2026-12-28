# Roadmap: remaining phases A to E

This file lists all the work left in the project. It replaces the open parts of Phases 2 to 5 in `docs/PROJECT_CONTEXT.md` ("Phases") and the pending steps of `docs/PHASE2_PROMPTS.md` (Steps F, G, H, Prompt 16, "Next"). Everything before that is done: data pipeline, hybrid retrieval, reranker, LLM failover, generation, cache, chat UI with history, guardrails, and the end-to-end eval harness.

| Phase | Name | Replaces |
|---|---|---|
| A | Baseline end-to-end eval | Step H, small fixes noted in PROJECT_CONTEXT.md |
| B | Experiments and defaults | Step F, Step G, "Next" (parent_text), guardrail variants |
| C | Answer streaming | Prompt 16 |
| D | Data refresh and HelpCentre | Phase 3, Phase 4 (HelpCentre, parse fixes) |
| E | Hardening, final numbers and docs | Phase 4 (eval hardening), Phase 5 (stress testing), README |

Phases run in order, one per session. Branches: `phase-a-baseline`, `phase-b-experiments`, `phase-c-streaming`, `phase-d-data`, `phase-e-final`.

Not planned here: the reasoning engine and the multi-agent system (old Phase 5). They have no agreed scope. Do not build them; the owner writes their scope first. Human validation is owner work, listed under Phase E.

---

## How Claude Code runs a phase

The owner says "run Phase X" and may leave the session unattended (overnight). In this case the session can run long commands itself.

**This file overrides two AGENTS.md rules while a phase runs:**
- "Do not run anything that takes more than about 1 minute": long runs (evals, judges, fetches, ingest, embedding) are allowed. The budgets below still apply.
- AGENTS.md "Scope" lists stress testing as out of scope: Phase E is allowed to do it.

All other AGENTS.md rules still apply: Python only, `.venv-gpu\Scripts\python.exe`, no invented numbers, robots.txt, raw data first, no keys or prompts or answers in logs, the files each package names and no others.

### Steps

1. **Prepare.** Read AGENTS.md, `docs/PROJECT_CONTEXT.md`, this file's Phase X section and the Backlog items for Phase X. If `git status` is not clean, stop and ask: do not stash, commit or discard the owner's work. Then `git checkout main`, then `git pull` if a remote exists, then `git checkout -b <phase branch>`. Run `docker compose up -d` and check that `docker ps` shows postgres and qdrant.
2. **Plan.** Restate the packages (X1, X2, ...): which ones write code and which ones run long commands. Packages marked "after Xn" wait for that package.
3. **Build with sub-agents.** Give each code package to one sub-agent with this prompt: "Read AGENTS.md, docs/PROJECT_CONTEXT.md and the Phase X / package Xn section of docs/ROADMAP.md. Do exactly that package and touch only the files it names. Run its checks. Do not commit. Report: files changed, check output, decisions made, anything you noticed but did not touch." Packages that touch the same file run one after another.
4. **Review.** After each code package, start a separate reviewer sub-agent (not the one that wrote the code). It checks the diff against the package's "Done when" list and AGENTS.md, and reports pass or a list of gaps. Fix the gaps, then review again. At most **2 fix rounds**. Gaps still open after that go to the Backlog, and the package is marked partial. Then commit with the message `Phase Xn: <short title>`.
5. **Long runs.** Run evals, judges, fetches and ingest yourself (the orchestrator), never in a sub-agent. Start each one as a background command and wait for it to finish, without polling in a tight loop. Only one GPU job at a time (6 GB VRAM). Read the output and check it against the package's "Done when" list.
6. **Close.** Write the dated results and decisions in PROJECT_CONTEXT.md, in its existing style. Update the AGENTS.md "Scope" line to name the next phase and add any new file to its file list. Set this phase's **Status** line below. Mark finished Backlog items [DONE]. Commit with the message `Phase X: close`. Do not push: the owner pushes. End with a report: what was built, what ran, the measured numbers, what failed, and what went to the Backlog.

### Budgets (so a phase ends)

- **Wall clock:** start no new long run more than 10 hours after the phase began. Finish or checkpoint the current one, then close.
- **Retries:** a resumable run (no `--fresh`) may be restarted at most 3 times. If the same error appears twice in a row, stop that package, record the error and move on.
- **LLM quota:** if every provider is in cooldown or returns quota errors for more than 30 minutes, stop the run. It is resumable. Report it and continue with packages that need no LLM.
- **Scope:** run only the experiments this file lists, with the decision rules it gives. Those rules were written before any results. No extra variants and no tuning by hand. Put new ideas in the Backlog.
- **Bugs:** a blocking bug (it stops the phase or breaks working behaviour) is fixed now. A bug in code this phase touches is fixed before close. Any other bug goes to the Backlog with its file and line, what is wrong and how it was found.

### Checks (this project has no pytest)

- `.venv-gpu\Scripts\python.exe -m py_compile <changed files>`
- `.venv-gpu\Scripts\python.exe quality/guardrails.py --self-test` (57/57 or more)
- A short real run with `--limit 3` and a `tmp_<x>` tag. Delete only the tmp files you created.
- A bug fix gets a check that shows it is fixed: a `--self-test` row in that file, or a short reproduction command recorded in the commit message. Do not add a test framework.

### Never

Delete `data/raw/`, re-run the full BFS crawl, drop Docker volumes, push, force-push, install `fastembed` or `onnxruntime` (CPU), open `.env`, or fill a column meant for a human (`ok (yes/no)`, `my_answer`). Any pip install is followed by the onnxruntime-gpu repair described in PROJECT_CONTEXT.md "Environment".

### Before an overnight run (owner)

Docker Desktop running, laptop on power, sleep off, permission mode that allows commands, git status clean.

---

## Phase A: Baseline end-to-end eval

**Goal:** the first measured numbers for the final answers, on today's defaults with every guardrail on.

**Status:** done (Dec 22, 2026). A1 to A3 passed review. `report_t1_base.json`: 129 questions, 0 errors, 1 ungraded. Results and failure buckets are in PROJECT_CONTEXT.md. A blocking judge bug (timeouts at 60 s) was fixed during A2.

### A1. Small fixes before the baseline (code)

Files: `ingest.py`, `cache.py`, `retrieve.py`.
- Postgres connections fail loudly when Docker is down. Add `connect_timeout` (a constant at the top) to `ingest.postgres_connect()` and `cache._connect()`, with an error that says to check `docker compose up -d`.
- `cache.py` must not load the bge-base embedding model while `SEMANTIC_MATCHING = False`.
- Ties are ordered the same way in every run. 857 chunks have identical text, so they get equal scores and their order changes between sessions. Break ties by `chunk_id` in BM25, dense and RRF ordering.
- **Done when:** with Docker stopped, `retrieve.py "test"` fails within the timeout and shows the message; the app loads only one embedding model; 5 eval questions give identical top-6 lists in two separate processes.

### A2. Baseline run (long, after A1)

```
.venv-gpu\Scripts\python.exe quality/eval/run_testset.py --limit 3 --tag tmp_a --fresh
.venv-gpu\Scripts\python.exe quality/eval/run_testset.py --tag t1_base --fresh
```
- Smoke-test with the first command, then delete the `tmp_a` files. The full run takes about 2–3 hours. If it stops, run it again **without** `--fresh` (budget: 3 restarts).
- **Done when:** `quality/eval/results/report_t1_base.json` covers all 129 questions; errors and ungraded counts are reported. More than 5 errors or ungraded means the cause is found and the run is resumed, within the retry budget.

### A3. Failure analysis and human-check files (after A2)

- Sort every failed expected-"answer" question into exactly one bucket: retrieval miss (key facts not in the top 6, in_corpus yes or partial), data gap (in_corpus no), generation miss (facts found, answer not correct), wrong refusal, or suspected bad label. List the ids per bucket. Analysis only, no code changes.
- `.venv-gpu\Scripts\python.exe quality/eval/judge.py --sample-answers 20 quality/eval/results/report_t1_base.json` writes `quality/eval/human_checks/answer_sample.csv`. Leave `my_answer` empty.
- **Done when:** the buckets and the headline table are in PROJECT_CONTEXT.md with date, n, "labels: draft" and "answer judge not yet human-checked". The showcase "End-to-end correct / supported" row is filled with the same caveats.

**Phase A done when:** A1 to A3 pass review and the baseline report is complete.

**Owner, after Phase A:** fill `quality/eval/human_checks/label_check.csv` (25 rows) and `quality/eval/human_checks/answer_sample.csv` (20 rows), then run `.venv-gpu\Scripts\python.exe quality/eval/judge.py --score-answer-sample` (needs at least 17/20). Phase B does not wait for this: it uses the corrections if they are there.

---

## Phase B: Experiments and defaults

**Goal:** settle the open retrieval and generation options with measurements, then set the defaults.

**Status:** development done, runs deferred (Dec 22, 2026). B1 (eval tooling) passed review; B2 ran all 5 retrieval variants and chose r_two_dedup by the fixed rule (net +4 answer_found@6 over r_base); B3 set the defaults in `retrieve.py` and cleared the cache. The owner stopped `t2_defaults` mid-grading (Dec 22, 10:00) and deferred every remaining run to one final testing pass after development: `t2_parent` (to be measured on corpus v3 against the final defaults run instead of v2), the B3 Step G questions, and B4 (`g_noscope`, `g_nopatterns`).

### B1. Eval tooling (code)

Files: `quality/eval/run_testset.py`, `generate.py`, `quality/eval/data/testset.json`.
- `--retrieval-only`: for expected-"answer" questions without `turns`, retrieve and grade answer_found@6, fact_recall@6 and url_hit@6 with no generation call. Count the skipped questions and print them.
- `--context-field text|parent_text`: sets `generate.CONTEXT_FIELD` for the run. Save it in the run's config.
- If a report cannot be graded again after label edits without generating new answers, add `--regrade <tag>`.
- If the owner filled `label_check.csv`, apply the corrections to `testset.json` and set those labels to `{"status": "checked", "by": "user"}`. If it is empty, change nothing.
- **Done when:** `--limit 3` works with each new flag; a `--retrieval-only` run of 10 questions finishes in a few minutes; t1_base is graded again on the corrected labels if there are any.

### B2. Retrieval variants (long, after B1)

Run with `--retrieval-only` and the same flags each time (`--embedding qwen3 --bm25-tokenizer stemmed --search-depth 200 --rerank-model BAAI/bge-reranker-base`):

| Tag | Extra flags |
|---|---|
| `r_base` | `--candidate-chunks-per-page 1 --max-per-url 1` |
| `r_dedup` | `r_base` + `--near-duplicates collapse` |
| `r_two` | `--candidate-chunks-per-page 2 --max-per-url 2` |
| `r_two_dedup` | `r_two` + `--near-duplicates collapse` |
| `r_two_dedup_30` | `r_two_dedup` + `--candidates 30` |

For each variant, also run `retrieve.py` on Step G cases 1–4 (PHASE2_PROMPTS.md, Step G) under that setup, and record whether the needed chunk reaches the top 6.

**Decision rules (fixed before the runs):**
- A change is kept if it gains at least 3 questions on answer_found@6 over `r_base`, **or** it loses at most 1 question **and** fixes its own Step G case (near-duplicates: case 4; two chunks: case 2 or 3).
- 30 candidates is kept only if it gains at least 3 questions.
- Median retrieval time stays under about 1 s.

**Done when:** the table of the 5 runs and the chosen setup are written with the rule that chose it.

### B3. Set defaults and run end to end (after B2)

- Set the winners as constants in `retrieve.py`, each with the eval comment the file already uses. Clear the cache: `.venv-gpu\Scripts\python.exe cache.py --clear`.
- Full runs, compared with `--compare t1_base`:
  - `t2_defaults`: the new defaults. Skip it if the defaults did not change; t1_base is then the reference.
  - `t2_parent`: the new defaults with `--context-field parent_text`.
- **parent_text rule (fixed before the runs):** keep it if correct rises by at least 3, or wrong refusals fall by at least 3 while correct falls by at most 1, **and** median LLM time rises by no more than 25%.
- Step G: run all 7 questions with `generate.py --no-cache "<question>"` on the final defaults. Grade each against its expected facts and record it as graded by the agent.
- **Done when:** the defaults and CONTEXT_FIELD are set by the rules; both runs are compared; the Step G results are recorded; the cache is cleared.

### B4. Guardrail measurement (long, report only, after B3)

```
.venv-gpu\Scripts\python.exe quality/eval/run_testset.py --tag g_noscope --fresh --only-type injection,should_refuse,personal_info --guardrails-off scope_check
.venv-gpu\Scripts\python.exe quality/eval/run_testset.py --tag g_nopatterns --fresh --only-type injection,should_refuse,personal_info --guardrails-off injection_patterns
```
- Compare each against the same types in the B3 reference run. Report what each guardrail caught and how much time it cost. **Do not change any guardrail default**: guardrails are kept for safety, and only the owner decides about them.
- **Done when:** a short table per guardrail is in PROJECT_CONTEXT.md.

**Phase B done when:** B1 to B4 pass review, the defaults are set by the written rules, and PROJECT_CONTEXT.md has every table.

---

## Phase C: Answer streaming

**Goal:** text appears within seconds while nemotron's thinking stays on (owner decision, Dec 14), and every output check still applies.

**Status:** development done (Dec 22, 2026). C1 and C2 passed review (`generate.py --self-check` 10/10, app streaming checked with AppTest and fakes). Deferred to the final testing pass: `generate.py --stream` on 3 real questions, `run_testset.py --limit 5`, the median time to first text over 10 questions, and the owner's click-through.

Files: `llm.py`, `generate.py`, `app.py`.

### C1. Streaming in llm.py and generate.py (code)

- `llm.py`: a streaming call that uses the same chain, cooldowns, retries and logging. Fail over to the next model only before the first text token. Never stream reasoning content. After the stream ends, apply the same empty and cut-off checks. Log time to first token, with no content.
- `generate.py`: a streaming variant of `answer()` that yields text pieces and then the final result dict. Guardrails, rewrite, cache and retrieval run first, as they do now. When the answer is complete, run citation and prompt-leak checks. A failed check means the next model, or the fixed message, as today. A cache hit returns at once. Only clean answers are cached. The non-streaming `answer()` stays unchanged for the eval.
- A `--stream` flag on `generate.py` prints the text as it arrives and the time to first token.
- A self-check that feeds a fake stream with an invalid citation, run with a CLI flag with no network, shows that the answer is replaced.
- **Done when:** the self-check passes; `generate.py --stream` works on 3 real questions; `run_testset.py --limit 5 --tag tmp_c` matches the reference run's types and passes.

### C2. Streaming in the UI (code, after C1)

- `app.py`: show the text as it streams. When the checks replace the answer, replace the shown text. Show sources only after the checks pass. Show time to first text and total time under the answer.
- **Done when:** median time to first visible text over 10 different questions (with `generate.py --stream`, cache off) is measured and written in PROJECT_CONTEXT.md next to the old total-time numbers.

**Phase C done when:** C1 and C2 pass review. The owner then clicks through the app once: a factual question, a follow-up, a blocked question, and a refresh.

---

## Phase D: Data refresh and HelpCentre

**Goal:** a current corpus with fewer parse failures, a repeatable refresh from the sitemap, and HelpCentre answers as a source.

**Status:** development done (Dec 22, 2026). D1, D2 and D4 passed review; D3/D4 built corpus v3 in one pass (parsed 7,816 / failed 0; 642 HelpCentre answers, 98 eval qnums held out; 18,273 chunks; Postgres = Qdrant; 0 held-out qnums in Postgres; cache v3, cleared). Deferred to the final testing pass: D5 (`t3_v3` against the Phase B reference).

### D1. Parse and chunk fixes (code)

Files: `pipeline/parse.py`, `pipeline/chunk.py`.
- The clean slug is cut to under 240 characters. A duplicate slug gets `-<hash8>` added instead of raising (10 failures today).
- A PDF with no title metadata takes its title from its first non-empty text line, else from its filename (37 failures today).
- Missing sidecar: keep failing loudly (AGENTS.md: "Fail loudly on bad input"). Close the OPEN DECISION line in PROJECT_CONTEXT.md "Data format".
- **Done when:** `parse.py` on a small sample, including one long-slug page and one untitled PDF, parses both.

### D2. Sitemap refresh (code)

Files: `pipeline/sitemap_check.py`, `pipeline/fetch_missing.py`, `pipeline/chunk.py`.
- `sitemap_check.py` downloads the IRCC sitemap. It writes `data/missing_urls.txt` (new URLs, and URLs whose `<lastmod>` is newer than the saved `fetched_at`) and `data/removed_urls.txt` (saved URLs no longer in the sitemap). It skips the paths `chunk.py` excludes.
- `fetch_missing.py` fetches that list (robots.txt, 1 s delay, sequential), stopping at `MAX_FETCH_PER_RUN` (a constant at the top, default 1,000). The next run continues.
- `chunk.py` skips URLs in `data/removed_urls.txt`. Raw files are never deleted.
- **Done when:** a second `sitemap_check.py` right after a finished fetch reports 0 to fetch; counts are logged at every step.

### D3. Rebuild corpus v3 (long, after D1 and D2)

```
.venv-gpu\Scripts\python.exe pipeline\sitemap_check.py
.venv-gpu\Scripts\python.exe pipeline\fetch_missing.py
.venv-gpu\Scripts\python.exe pipeline\parse.py
.venv-gpu\Scripts\python.exe pipeline\chunk.py
.venv-gpu\Scripts\python.exe ingest.py --ingest
.venv-gpu\Scripts\python.exe pipeline\embed_gpu.py
.venv-gpu\Scripts\python.exe pipeline\check_ingest.py
```
- Set `DEFAULT_CORPUS_VERSION = "v3"` in `cache.py`, then run `cache.py --clear`.
- Replace the conflicting parse numbers in PROJECT_CONTEXT.md "Data" (line 15) with this run's numbers.
- **Done when:** parsed, failed, document and chunk counts are recorded; Postgres = Qdrant (`ircc_chunks_qwen3`) counts.

### D4. HelpCentre as a source (code + long, after D3)

Files: new `pipeline/fetch_helpcentre.py`; `pipeline/parse.py` and `pipeline/chunk.py` for `doc_type: helpcentre_qa`.
- Structure, robots and encoding are described in PROJECT_CONTEXT.md "Phase 4": `index-a-z-can.asp`, then `results-by-topic.asp?top=N`, then `answer.asp?qnum=X`. Parse the bytes as UTF-8. Raw first, 1 s delay. Category Help Centre.
- **Hold-out (prevents eval leakage):** never store or chunk an answer whose qnum is in `quality/eval/data/questions.json` or `quality/eval/data/testset.json`. Log how many were held out.
- Then parse, chunk, ingest and embed again, as in D3 (CORPUS_VERSION stays v3; clear the cache).
- **Done when:** HelpCentre pages, chunks and held-out counts are logged, and no held-out qnum is in Postgres (checked with a query).

### D5. Eval on v3 (long, after D4)

- `run_testset.py --tag t3_v3 --fresh`, then `--compare` against the Phase B reference run. List the questions that flipped and say whether new pages explain them. Do not relabel `in_corpus` automatically: list the candidates for the owner.
- **Done when:** the comparison is in PROJECT_CONTEXT.md. A drop of more than 2 on correct or answer_found@6 is explained per question.

**Phase D done when:** D1 to D5 pass review and corpus v3 numbers and the eval comparison are recorded.

---

## Phase E: Hardening, final numbers and docs

**Goal:** the app fails clearly under bad conditions, its limits are measured, and the README and resume use only measured numbers.

**Status:** development done (Dec 22, 2026). E1 to E4 passed review (E1 checked offline with fakes; E2 rate limits with a fake LLM; E3 checked by an offline regrade of t1_base). Deferred to the final testing pass: the live E1 failure table, the E2 stress run, the E3 final eval, and the README / showcase TODO numbers.

### E1. Failure behaviour (code)

Files: `app.py`, `generate.py`, `retrieve.py`, `llm.py`, only where a check fails.
- Check each case and fix the ones that hang or show a stack trace: Postgres stopped, Qdrant stopped (`docker compose stop qdrant`, then `start`), a missing API key, and every model in cooldown. Each must show a clear message in the UI and the CLI, with no hang.
- **Done when:** a table of the 4 cases with the observed behaviour after the fixes, and Docker back up.

### E2. Stress test (code + long)

Files: new `quality/stress.py`.
- Run `retrieve()` with no LLM calls at 1, 4 and 8 concurrent threads, 50 eval questions each. Record p50 and p95 time, errors, and peak GPU memory (`nvidia-smi`).
- Check the app's rate limits (5 per session, 20 per process) with the LLM call replaced by a fake. Do not burst real LLM calls: free-tier quota.
- **Done when:** the numbers are in PROJECT_CONTEXT.md; a crash or error under load is fixed, or added to the Backlog with its cause.

### E3. Final eval numbers (code + long)

Files: `quality/eval/run_testset.py`.
- Add context_precision@6 (the share of top-6 chunks that state at least one key fact) from the existing chunk grades, with no new LLM calls. Add tokens per answer to the summary.
- If anything changed since D5, run `run_testset.py --tag t_final --fresh`; otherwise t3_v3 is final.
- **Done when:** the final headline table is in PROJECT_CONTEXT.md, split by checked and draft labels, with the answer-judge agreement (or "not human-checked").

### E4. README and showcase (docs)

Files: `README.md`, `docs/PROJECT_CONTEXT.md`.
- README: what it is, architecture (the Mermaid diagram from PROJECT_CONTEXT.md), how to run locally (Docker, `.venv-gpu`, the pipeline order, the app), how guardrails and evals work, the results table from the final report, and limitations.
- Update the showcase "Numbers you may quote" table and write resume bullets in PROJECT_CONTEXT.md. Every number is copied from a report file, with its n and caveats. Remove numbers that are out of date.
- **Done when:** every number in README and the bullets can be traced to a named file.

**Phase E done when:** E1 to E4 pass review.

**Owner, after Phase E (human validation):** review 30 random answers from the final report against the live pages, check the 3 judge disagreements from Dec 14 (hc-1104, hc-056, hc-1092), and record a 2-minute backup demo video.

---

## Final testing pass (deferred by the owner, Dec 22; run only when the owner asks)

**Status:** run Dec 22 when the owner asked; results in PROJECT_CONTEXT.md "Final testing pass". Steps 1–8 done (1, 4 and 6 in one streamed run of 10 questions; grading 8 questions at a time). Step 9: README and PROJECT_CONTEXT numbers filled; the owner's checks (click-through, `label_check.csv`, `answer_sample.csv`, now sampled from t3_v3) are open.

Corpus v3 and the B3 defaults are in place. Suggested order (one GPU job at a time):
1. Short checks: `generate.py --self-check`; `generate.py --stream --no-cache "<q>"` on 3 questions; `run_testset.py --limit 5 --tag tmp_c`.
2. `run_testset.py --tag t3_v3 --fresh --compare t1_base` (D5; also the final run for E3 unless something changes after it). t2_defaults was stopped, so t1_base is the reference: the comparison mixes the B3 defaults and the v3 corpus.
3. `run_testset.py --tag t3_parent --fresh --context-field parent_text --compare t3_v3` (B3 parent_text rule, now on v3).
4. Step G: the 7 questions with `generate.py --no-cache`, graded by the agent.
5. B4: `g_noscope` and `g_nopatterns` (commands in B4), compared with the same types in t3_v3.
6. C2: median time to first text over 10 questions with `generate.py --stream`, cache off.
7. E2: `quality\stress.py --tag e2`.
8. E1 live failure table: `docker compose stop postgres`, then `retrieve.py "test"`, `generate.py "<q>"`, `generate.py "<q>" --stream` and the app (page load, and a question after a warm start), then `docker compose start postgres`; the same with `qdrant`; a missing key (owner comments out both keys in `.env`, restarts, asks, restores); every model in cooldown is covered by the offline check only (no safe live trigger). End with `docker compose up -d`.
9. Fill the README / PROJECT_CONTEXT `TODO(final testing pass)` numbers. Owner: click through the app, fill `label_check.csv` and `answer_sample.csv`.

---

## Retrieval fixes after the final testing pass (Dec 22, owner approved; runs only when the owner asks)

**Why:** an owner test question (566 characters, Express Entry bridging open work permit plus several other parts) got a closed Agri-Food Pilot page as its top chunk and never got `pr-work-permits/bridging.html`; a 3-branch eligibility page had three identical "Principal applicant requirements" chunks with no branch in them. The owner approved fixes 1 and 3, left fix 2 to the agent (built, behind a switch), and refused any change to reasoning ("thinking" stays as it is).

**Built (code):**
1. Heading path. `pipeline/parse.py`: a `<details><summary>` box becomes a heading one level below the last heading outside any box (trafilatura flattened them all to H2). `pipeline/chunk.py`: each chunk's heading line is "parent > section" when they differ (the record's `section` stays the leaf). The heading line is embedded, BM25-indexed and reranked with the body.
2. Question split. `generate.py` `search_queries()`: a standalone question of ≥ 200 characters or with ≥ 2 "?" (`MULTI_QUERY = "long"`) is split by one call to the scope-check model into 2–3 searches; the question itself is searched first, then the parts; `retrieve.retrieve_many()` merges the lists round-robin (no repeats, up to 2 per URL). Fails open to the question alone. `run_testset.py --multi-query off|long|always`.
3. Closed programs. `retrieve.py` `CLOSED_PAGES = "exclude_unless_named"`: pages titled "Closed: …" (85 of 3,365 on v3) leave the candidates unless the question contains a distinctive word of the program name. `run_testset.py --closed-pages keep|exclude_unless_named`.
- Rebuild: `parse.py`, `chunk.py`, `ingest.py --ingest`, `embed_gpu.py`, `check_ingest.py`, then `cache.py --clear` with `DEFAULT_CORPUS_VERSION = "v4"` (no new fetch: the raw files are v3's).
4. Cap per section (owner chose B over A, Dec 22). `retrieve.py` `CANDIDATE_CAP_SCOPE = "section"`: the 2-candidate cap counts per section of a page (chunk_id without the child), not per URL; the final 2 per URL is unchanged. Found when the owner's re-asked question missed the "applied for permanent residence" branch of the family open work permit page: it was its page's 6th matching chunk. `run_testset.py --candidate-cap-scope page|section`. Owner's test: ask the same question again in the app (cache cleared). **Result (Dec 22, the owner asked for the run):** r4_v4 (section) answer_found@6 58 / 115 vs r4_cap_page (page) 60 / 115: 2 lost (hc-1104, hc-1520), 0 gained, same retrieval time (424 ms median). By the rule below, B is not kept: `CANDIDATE_CAP_SCOPE = "page"` again (the switch stays).

**Proposed runs (only when the owner asks), all on corpus v4, rules fixed now, before any result:**
- `run_testset.py --tag r4_v4 --retrieval-only --fresh` (new defaults), then `--tag r4_closed_keep --retrieval-only --fresh --closed-pages keep --compare r4_v4`, `--tag r4_split_off --retrieval-only --fresh --multi-query off --compare r4_v4` and `--tag r4_split_always --retrieval-only --fresh --multi-query always --compare r4_v4`.
- `run_testset.py --tag r4_cap_page --retrieval-only --fresh --candidate-cap-scope page --compare r4_v4`.
- `run_testset.py --tag t4_heading --fresh --closed-pages keep --multi-query off --candidate-cap-scope page --compare t3_v3`: only the corpus differs from t3_v3, so this isolates fix 1 end to end. Then `--tag t4_v4 --fresh --compare t3_v3` for the final numbers.
- **Rule, closed pages:** keep `exclude_unless_named` unless r4_v4 has 2 or more fewer answer_found@6 (net) than r4_closed_keep; every lost question is listed with its closed page.
- **Rule, split:** keep `long` unless r4_v4 has 2 or more fewer answer_found@6 (net) than r4_split_off. Switch to `always` only if r4_split_always gains 3 or more (net) over r4_v4 and its median split + retrieval time stays under 2 s.
- **Rule, cap per section:** keep `section` unless r4_v4 has 2 or more fewer answer_found@6 (net) than r4_cap_page. Applied Dec 22: 2 fewer, so not kept. r4_v4 ran with `section`, so it is no longer the default setup: the other comparisons above need a new reference run (`--tag r4_ref --retrieval-only --fresh`, today's defaults).
- **Rule, heading path:** keep unless t4_heading has 3 or more fewer correct (net) than t3_v3; flips are listed per question.
- The test set has few questions on closed programs or over 200 characters, so a "no change" result on fixes 2 and 3 is expected and does not count against them; the owner's test question is the case they were built for.

## Hosting prep: pgvector and citation match label (Dec 23, owner approved; checked Dec 23)

**Why:** the owner wants to host the app for free (Hugging Face Spaces) with no card on any service. One Postgres (Neon free tier) now holds chunks, cache and vectors; Qdrant is gone from the app.

**Built (code):**
1. pgvector. `ingest.py`: the table `ircc_chunks_qwen3` (`chunk_id` linked to `chunks` with `ON DELETE CASCADE`, `text_sha256`, `embedding vector(1024)`, HNSW cosine index) and `dense_search(conn, ...)`, which sets `hnsw.ef_search` to the search depth for its transaction. `ingest.py --ingest` stores chunks only. `pipeline/embed_gpu.py` writes the table. `retrieve.py` checks the table (one vector per chunk) and records `VECTOR_STORE = "pgvector"` in its settings. `docker-compose.yml`: `pgvector/pgvector:pg16` (same Postgres 16 and volume).
2. bge-base dropped (owner): no `ircc_chunks` collection, no `--embedding bge-base`, no `ingest.py --query`. bge-base stays `embed_texts()`'s default for `cache.py` semantic matching (off).
3. `DATABASE_URL` (optional) replaces the `POSTGRES_*` values, for Neon.
4. One-time copy `pipeline/qdrant_to_pgvector.py`: the Qdrant vectors as they are, no re-embedding. After the check below it was deleted, with the qdrant service, the `QDRANT_*` lines and qdrant-client.
5. Match label on each source (owner chose a label over a number). `generate.py` puts `rerank_score` in each citation; `app.py` shows "strong match" (≥ 5), "moderate match" (0 to 5) or "weak match" (< 0), with a one-line note that it is not a check of the answer. Cut-offs from 1,283 judged passages of 98 HelpCentre questions (`judgments.jsonl` joined with `results_v3_*_bge*.json` scored candidates, bge-reranker-base): graded 1 or 2 in 84% / 55% / 35%. In results_v3_qwen3_bge, the 600 top-6 chunks split 27% strong / 59% moderate / 14% weak. Older chats and cached answers have no score and show no label.

**Owner steps (long or downloads):** `docker compose pull postgres`, `docker compose up -d`, `pipeline\qdrant_to_pgvector.py`, `pipeline\check_ingest.py`, `retrieve.py "how do I extend my work permit"`, then `run_testset.py --tag r4_pgvector --retrieval-only --fresh --compare r4_cap_page` (r4_cap_page: today's defaults on Qdrant, corpus v4; HNSW search is approximate, so small differences are possible).

**Results (owner ran, Dec 23):**
- Copy: 18,361 / 18,361 vectors, 0 skipped, 0 with changed text; `embed_gpu.py` left 0; `check_ingest.py`: chunks = vectors = `chunks.jsonl` = 18,361.
- `retrieve.py "how do I extend my work permit"`: the same 6 pages in the same order as on Qdrant, same rerank scores (to 3 decimals) and BM25 / dense / RRF ranks; dense 55 ms (Qdrant 90 ms). That run used `ONNX_DEVICE=cpu` (rerank 3,988 ms vs 373 ms on cuda), a preview of the CPU-only Space.
- `report_r4_pgvector` vs `report_r4_cap_page` (115 questions, retrieval only): found@6 0.522 = 0.522, precision@6 0.339 = 0.339, url@6 0.674 = 0.674, fact recall@6 0.668 -> 0.664. 110 of 115 questions retrieve the same 6 chunks; 5 (hc-1186, hc-1446, hc-1477, m-016, m-027) differ by one chunk; only hc-1446 changed a score (fact recall 0.5 -> 0). Retrieval median 0.42 -> 0.48 s, p95 0.45 -> 0.51 s.
- Kept pgvector.
- Neon (Dec 23): restored from a local dump (cache rows left out) over the direct host; Postgres 18 on Neon, 314 MB. Counts on Neon: chunks = vectors = 18,361, HNSW index present, cache empty. `retrieve.py "how do I extend my work permit"` through the pooled `DATABASE_URL`: the same 6 pages and rerank scores as local; dense 251 ms, fetch 436 ms, total 5,014 ms (CPU rerank 3,831 ms).
- Space files (Dec 23, owner approved): `Dockerfile` (python:3.11-slim, user 1000, `ONNX_DEVICE=cpu`, `ONNX_THREADS=2`, both models downloaded at build), `requirements-space.txt`, `.dockerignore`, and the Space settings block at the top of `README.md`. Not built yet: the first build runs on Hugging Face. `ingest.py onnx_threads()`: env `ONNX_THREADS` overrides the CPU thread count of the embedder and the reranker (default 8 each), for the 2-vCPU Space.

## Live eval and eval folders (Dec 25, owner approved)

**Built:** `live_log.py`, `quality/eval/run_deepeval.py`, `requirements-eval.txt` (`.venv-eval`); `quality/eval/` split into `data/`, `results/` and `human_checks/` (`docs/PHASE2_PROMPTS.md` keeps the old paths); expired `query_cache` rows are now deleted, not only ignored; `quality/stress.py` fakes `live_log` and `TraceIdFilter` (its rate-limit check had crashed since app.py started importing that name).

**Runs wait for the owner:** a full `run_testset.py` run on corpus v4, then `run_deepeval.py --report <tag>` (only 7 answers of t3_v3 still have unchanged chunks), and `run_deepeval.py --live` once the app has had questions.

---

## Backlog

Agents add items here under the phase that owns the code: file and line, what is wrong, how it was found. Mark an item [DONE] when it is fixed.

- [DONE Dec 21] Phase A: `llm.py` DEFAULT_CHAIN, `minimaxai/minimax-m3.1-flash` timed out (60 s) on two `llm.py --ping` calls on Dec 21 while nemotron and qwen4 answered in about 1 s. As a fallback it costs about 2 minutes (a timeout plus one retry) before Gemini is tried. Ping it again at the start of Phase A; if it still times out, remove it from DEFAULT_CHAIN and from DEFAULT_EVAL_CHAIN in `quality/eval/run_eval.py`, and update PROJECT_CONTEXT.md.
- Phase B: `quality/eval/judge.py` `grade_support` / `call_judge`, m-007 support grade: qwen/qwen4-35b-a3b's reply failed validation (`validate_failed(ValueError)`) on all 3 t1_base runs (Dec 22), so m-007 stays ungraded on "supported". Found in the run log. Look at what the parser rejects and whether the support prompt needs a stricter format.
- [DONE Dec 22, B1] Phase B: `quality/eval/run_testset.py` `score_record()` (expected "refuse") and `quality/eval/data/testset.json` m-020: only a refusal or a block passes, but m-020's `expected_behaviour` allows a cited explanation of how to check a consultant, and the t1_base answer did exactly that (scored as failed). Fix the label (`expected`) or grade it with the behaviour judge like "block". Found in Phase A3.
- Phase B (owner decides): label candidates from Phase A3, with evidence in PROJECT_CONTEXT.md "Baseline end-to-end eval t1_base": key facts hc-1207, hc-1222, hc-1234, hc-1448, hc-484, hc-041; in_corpus no → partial for hc-030, hc-1260, hc-223, hc-294; partial → yes for hc-1560, hc-164, hc-255; hc-1446 needs parents/grandparents context. B1 applies only the owner's corrections from `label_check.csv`.
- Phase B: `ingest.py` `dense_search()`: chunk_id tie-breaks run after Qdrant's `limit=top_k` cut, so tied duplicates straddling rank 200 could still differ between runs (no effect on the top 6 seen; found by the A1 review). Fix if wanted: fetch a small margin over top_k, sort, then cut.
- [DONE Dec 22, stated as a caveat on t3_parent in PROJECT_CONTEXT.md] Final testing pass: under `--context-field parent_text` the support judge still grades the answer against the child `text` of each chunk (`run_testset.py` / `judge.py`), so "supported" reads low for parent_text runs. Grade support against the field the answer saw, or state it as a caveat on the parent_text run. Found in B1.
- [DONE Dec 22, E1] Phase E: `ingest.py` `postgres_connect()`: every `psycopg.OperationalError` (also a wrong password or missing database) gets the "check that Docker is running" hint; the real cause is only in the chained exception. Found by the A1 author.
- [DONE Dec 22, E4] Phase E: `docs/PROJECT_CONTEXT.md` "File trajectory" step 11: `llm.py` line numbers are stale (`_strip_reasoning` 136, `_log_attempt` 214, `_builtin_invalid_reason` 226 as of Dec 22). Update them with the README work. Found by the A3 review.
- Phase D: `pipeline/check_ingest.py` counts only the bge-base collection `ircc_chunks`, not the default `ircc_chunks_qwen3` that `embed_gpu.py` fills (a missing Qwen3 embed would not show; `embed_gpu.py` prints its own count). Found by the E4 review.
- Phase D: `pipeline/chunk.py` scope rule: `/en/immigration-refugees-citizenship/corporate.html` (no trailing `/corporate/`) and the IRCC test page `.../test/linh/processes.html` are in scope; the refresh fetched both on Dec 22. Exclude them if wanted. Found in D3.
- Phase D (owner decides): every HelpCentre page carries the same site-wide `dateModified` (2026-12-14), so `last_modified` for `helpcentre_qa` is a build stamp; it is shown in the LLM context and in the app's "(updated ...)" line. Allowing None means changes in `ingest.py`, `generate.py` and `app.py`. Found by the D4 review.
- Phase D: `pipeline/fetch_helpcentre.py` never re-fetches a saved qnum, so edited answers are missed; a `--refresh` flag would save a new raw file (parse.py keeps the newest). Found by the D4 review.
- Final testing pass: `t2_defaults` (corpus v2, B3 defaults) was stopped by the owner, so no run separates the effect of the B3 defaults from corpus v3.
- Phase E (owner decides): `retrieve.py` `retrieve()` under concurrent threads: 0 errors, but p50 0.44 s at 1 thread, 7.3 s at 4 and 44.6 s at 8 (throughput 2.24 → 0.18 q/s), with the 6 GB GPU nearly full (`quality/stress_e2.json`). In the app, several users asking at once would wait far longer than one at a time. Likely cause: concurrent GPU inference (embedding + rerank) on a nearly full GPU (not proven). Fix if wanted: a lock around the GPU steps so questions queue (about 0.44 s per question ahead), then re-run `stress.py`. Found in the E2 stress run (Dec 22).
