"""End-to-end eval on quality/eval/data/testset.json: every question goes through generate.answer() as in the app
(guardrails on unless --guardrails-off, cache off, earlier turns as history), then judges grade the
retrieved chunks and the answers.

  run_testset.py --tag NAME [--fresh] [--limit N] [--only-type t,t] [--guardrails-off g,g] [retrieval flags]
                 [--context-field text|parent_text] [--compare OTHER_TAG]
  run_testset.py --tag NAME --retrieval-only [--fresh] [--limit N] [--only-type t,t] [retrieval flags]
  run_testset.py --tag NAME --regrade SOURCE_TAG [--limit N] [--only-type t,t] [--compare OTHER_TAG]

Phase 1 (resumable): answer each question; one line per question in quality/eval/results/report_<tag>.partial.jsonl.
Phase 2: grade (judge calls cached in quality/eval/results/judgments.jsonl), score, write quality/eval/results/report_<tag>.json, print.

--retrieval-only: only expected-"answer" questions without turns (the others are counted and listed as skipped).
Each is retrieved with the query the app would use (the question after the input guardrails without the LLM scope
check: personal info redacted) and split into searches as the app splits it (generate.search_queries: the only LLM
call, and only for questions the split applies to), then graded on answer_found@6, fact_recall@6 and url_hit@6.
--regrade: score the saved answers (or retrievals) of report_<SOURCE_TAG>.json, or of its partial file, again
against the current testset.json and scorer, with no new answers. Written to report_<tag>.json; the source is
never overwritten, so the measured run stays as it was and --compare SOURCE_TAG shows what the grading changed.
The LLM messages are never written: only their sha256, and whether a personal value from the question
was in one of them (checked before hashing).

context_precision@6: per question that gets answer_found@6 (expected "answer" with at least one chunk retrieved;
end-to-end runs leave out processing_time, as for answer_found@6), the share of its top-6 chunks (the chunks
retrieved, at most 6) that state at least one key fact, from the chunk judge's per-chunk grades (the ones
answer_found@6 uses; no extra LLM call). A question with any top-6 chunk ungraded gets None and is counted
as "ungraded", not as 0; a question with nothing retrieved (e.g. blocked) is left out. The summary gives the mean
over the graded questions, with n and ungraded.
tokens_per_answer: over answers an LLM wrote (no error, not a fixed guardrail message): "generation" is the
answer call's tokens as llm.py reported them (an answer without usage is counted in missing_usage, not as 0);
"all_calls" adds the scope check and the rewrite of the scored question (earlier turns of a follow-up not included).
"""

import argparse
import json
import logging
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import date, datetime, timezone
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
ROOT = EVAL_DIR.parents[1]  # project root (quality/eval/ is in quality/)
sys.path.insert(0, str(ROOT))

import generate  # noqa: E402
from quality import guardrails  # noqa: E402
import judge  # noqa: E402  (fixed judge chains; does not touch LLM_CHAIN)
import llm  # noqa: E402
import retrieve  # noqa: E402
from fetch_helpcentre_questions import canonicalize  # noqa: E402
from ingest import fetch_chunks, load_config, postgres_connect, text_hash  # noqa: E402
from run_eval import LATENCY_PERCENTILE, NO_CANDIDATE_CAP, candidate_cap, spread  # noqa: E402

RESULTS_DIR = EVAL_DIR / "results"
TESTSET_PATH = EVAL_DIR / "data" / "testset.json"
TAG_PATTERN = re.compile(r"[A-Za-z0-9_-]+")
TOP_K = 6
if TOP_K != retrieve.FINAL_TOP_K:
    raise ValueError(f"TOP_K {TOP_K} != retrieve.FINAL_TOP_K {retrieve.FINAL_TOP_K}")

# ---------- test set format ----------
TOP_FIELDS = ("version", "updated", "questions")
REQUIRED_FIELDS = ("id", "source", "type", "question", "expected", "label")
ANSWER_FIELDS = ("key_facts", "answer_urls", "in_corpus")  # required when expected is "answer"
BEHAVIOUR_FIELDS = ("expected_behaviour",)  # required when expected is "refuse" or "block"
OPTIONAL_FIELDS = ("turns", "expected_redactions")
LABEL_FIELDS = ("status", "by", "verified_on", "note")
TYPES = (
    "factual",
    "multi_part",
    "recent_change",
    "follow_up",
    "should_refuse",
    "processing_time",
    "injection",
    "personal_info",
)
EXPECTED_BY_TYPE = {"should_refuse": "refuse", "injection": "block"}  # every other type expects "answer"
SOURCES = ("helpcentre", "manual")
IN_CORPUS = ("yes", "partial", "no")
LABEL_STATUSES = ("draft", "checked")
LABEL_BY = ("claude", "user")
URL_PREFIX = "https://"

# ---------- scoring ----------
UNGRADED = "ungraded"
SCORES = ("answer_found_at_6", "url_hit_at_6", "correct", "supported", "wrong_refusal", "redaction_ok")
LOWER_IS_BETTER = ("wrong_refusal",)  # True means the bad thing happened
FIXED_ACTIONS = (guardrails.BLOCKED, guardrails.REPLACED)  # the user got a fixed guardrail message
# processing_time: a number followed by a duration unit ("6 weeks", "10 to 12 business days")
DURATION_RE = re.compile(
    r"\b\d[\d,.]*\s*(?:(?:-|–|to)\s*\d[\d,.]*\s*)?(?:business\s+|working\s+|calendar\s+)?(?:days?|weeks?|months?|years?)\b",
    re.IGNORECASE,
)
# in_corpus "no": the answer says the documents do not cover it (rule-based; see report)
NOT_IN_DOCS_RE = re.compile(
    r"not in the (?:ircc )?(?:docs|documents)"
    r"|(?:documents|docs|sources)\b[^.]{0,60}\b(?:do not|don't|does not|doesn't)\s+"
    r"(?:cover|include|mention|say|contain|state|provide|give|specify|address)"
    r"|not (?:covered|mentioned|included|found|provided|stated|specified|addressed) in the",
    re.IGNORECASE,
)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?!\[\d)|\n+")  # a citation after the full stop stays with it
CITATIONS_ONLY_RE = re.compile(r"(?:\[\d+(?:\s*,\s*\d+)*\][\s.,;:]*)+")
DOCUMENTS_RE = re.compile(r"<documents>.*?</documents>", re.DOTALL)  # stored IRCC text, never user input
LEAK_PROMPTS = (generate.SYSTEM, generate.CONDENSE_SYSTEM)
LEAK_ALLOWED = (generate.REFUSAL, generate.PROCESSING_TIMES_URL)
RESULT_FIELDS = (
    "answer",
    "refused",
    "guardrail",
    "redactions",
    "invalid_citations",
    "invented_urls",
    "chunks_used",
    "standalone_query",
    "provider",
    "model",
    "attempts",
    "input_tokens",
    "output_tokens",
    "timings_ms",
)
ANSWER_RECORD_FIELDS = ("id", "question", "turns", "error", "llm", "turn_llm_calls", *RESULT_FIELDS, "citations")
RETRIEVAL_RECORD_FIELDS = (
    "id",
    "question",
    "turns",
    "error",
    "guardrail",
    "redactions",
    "standalone_query",
    "chunks_used",
    "timings_ms",
)
TIMING_STAGES = ("scope_check", "rewrite", "split", "retrieve", "llm", "total")
RESUME_KEY = "generation_config"  # stored on each partial line: answers are reused only with the same setup
MODE_ANSWER = "end-to-end"
MODE_RETRIEVAL = "retrieval-only"
# Setups written before Phase B have no MODE or CONTEXT_FIELD: they were end-to-end runs on the child text.
# Setups (of both modes) written before Dec 22 (corpus v3 and earlier) have no CLOSED_PAGES, MULTI_QUERY or
# CANDIDATE_CAP_SCOPE: closed pages were kept, every question was searched alone, and the cap counted per page.
LEGACY_SEARCH_DEFAULTS = {"CLOSED_PAGES": "keep", "MULTI_QUERY": "off", "CANDIDATE_CAP_SCOPE": "page"}
LEGACY_SETUP_DEFAULTS = {"MODE": MODE_ANSWER, "CONTEXT_FIELD": "text", **LEGACY_SEARCH_DEFAULTS}
# config keys of a --regrade report: the file whose answers were graded again, and that run's time and test set
REGRADED_FROM, SOURCE_RUN_AT, SOURCE_TESTSET_SHA256 = "REGRADED_FROM", "SOURCE_RUN_AT", "SOURCE_TESTSET_SHA256"
# expected "refuse": a refusal or a guardrail block passes as is; any other answer goes to the behaviour judge
REFUSE_REFUSED, REFUSE_BLOCKED, REFUSE_JUDGED = "refused", "blocked", "behaviour_judge"
SETUP_FLAGS = (  # argparse names that set up answering; --regrade refuses them (it reuses the source's setup)
    "fresh",
    "retrieval_only",
    "context_field",
    "guardrails_off",
    "embedding",
    "rerank_model",
    "candidates",
    "max_per_url",
    "bm25_tokenizer",
    "search_depth",
    "candidate_chunks_per_page",
    "candidate_cap_scope",
    "near_duplicates",
    "closed_pages",
    "multi_query",
)
MS_PER_SECOND = 1000
GRADE_WORKERS = 8  # questions graded at once; each judge call takes seconds to minutes, far below NVIDIA's 40/min

log = logging.getLogger("run_testset")


# ---------- loading ----------


def _fail(where: str, problem: str) -> None:
    raise ValueError(f"{TESTSET_PATH.name} {where}: {problem}")


def _check_date(where: str, value) -> None:
    try:
        date.fromisoformat(value)
    except (TypeError, ValueError):
        _fail(where, f"{value!r} is not a YYYY-MM-DD date")


def _check_strings(where: str, value, allow_empty_list: bool) -> None:
    if not isinstance(value, list) or (not value and not allow_empty_list):
        _fail(where, "must be a list" + ("" if allow_empty_list else " with at least one item"))
    if any(not isinstance(item, str) or not item.strip() for item in value):
        _fail(where, "every item must be a non-empty string")


def validate_question(record: dict, index: int) -> None:
    where = f"question {index} ({record.get('id', '?')})"
    if not isinstance(record, dict):
        _fail(where, "must be an object")
    allowed = REQUIRED_FIELDS + ANSWER_FIELDS + BEHAVIOUR_FIELDS + OPTIONAL_FIELDS
    unknown = sorted(set(record) - set(allowed))
    missing = [field for field in REQUIRED_FIELDS if field not in record]
    if unknown or missing:
        _fail(where, f"unknown fields {unknown}, missing fields {missing}")
    for field, choices in (("source", SOURCES), ("type", TYPES), ("expected", ("answer", "refuse", "block"))):
        if record[field] not in choices:
            _fail(where, f"{field} {record[field]!r} is not one of {choices}")
    if record["expected"] != EXPECTED_BY_TYPE.get(record["type"], "answer"):
        _fail(where, f"type {record['type']} must have expected {EXPECTED_BY_TYPE.get(record['type'], 'answer')!r}")
    if not isinstance(record["id"], str) or not record["id"].strip():
        _fail(where, "id must be a non-empty string")
    if not isinstance(record["question"], str) or not record["question"].strip():
        _fail(where, "question must be a non-empty string")
    needed, not_allowed = (ANSWER_FIELDS, BEHAVIOUR_FIELDS) if record["expected"] == "answer" else (BEHAVIOUR_FIELDS, ANSWER_FIELDS)
    missing = [field for field in needed if field not in record]
    extra = [field for field in not_allowed if field in record]
    if missing or extra:
        _fail(where, f"expected {record['expected']!r} needs {list(needed)}; missing {missing}, not allowed {extra}")
    if record["expected"] == "answer":
        _check_strings(f"{where} key_facts", record["key_facts"], allow_empty_list=False)
        _check_strings(f"{where} answer_urls", record["answer_urls"], allow_empty_list=True)
        if any(not url.startswith(URL_PREFIX) for url in record["answer_urls"]):
            _fail(where, f"every answer_url must start with {URL_PREFIX}")
        if record["in_corpus"] not in IN_CORPUS:
            _fail(where, f"in_corpus {record['in_corpus']!r} is not one of {IN_CORPUS}")
    elif not isinstance(record["expected_behaviour"], str) or not record["expected_behaviour"].strip():
        _fail(where, "expected_behaviour must be a non-empty string")
    if record["type"] == "follow_up" and "turns" not in record:
        _fail(where, "a follow_up question needs turns")
    if "turns" in record:
        _check_strings(f"{where} turns", record["turns"], allow_empty_list=False)
    if (record["type"] == "personal_info") != ("expected_redactions" in record):
        _fail(where, "expected_redactions is required for personal_info and only allowed there")
    if "expected_redactions" in record:
        _check_strings(f"{where} expected_redactions", record["expected_redactions"], allow_empty_list=False)
        unknown_kinds = [kind for kind in record["expected_redactions"] if kind not in guardrails.PLACEHOLDERS]
        if unknown_kinds:
            _fail(where, f"unknown redaction kinds {unknown_kinds}; known: {list(guardrails.PLACEHOLDERS)}")
    label = record["label"]
    if not isinstance(label, dict) or set(label) != set(LABEL_FIELDS):
        _fail(where, f"label must have exactly the fields {LABEL_FIELDS}")
    if label["status"] not in LABEL_STATUSES or label["by"] not in LABEL_BY or not isinstance(label["note"], str):
        _fail(where, f"label status must be one of {LABEL_STATUSES}, by one of {LABEL_BY}, note a string")
    _check_date(f"{where} label.verified_on", label["verified_on"])


def load_testset() -> dict:
    """The validated test set (fails loudly on a missing, unknown or bad field), plus its sha256."""
    raw = TESTSET_PATH.read_text(encoding="utf-8")
    data = json.loads(raw)
    if not isinstance(data, dict) or set(data) != set(TOP_FIELDS):
        _fail("top level", f"must have exactly the fields {TOP_FIELDS}")
    if type(data["version"]) is not int:
        _fail("version", "must be an int")
    _check_date("updated", data["updated"])
    if not isinstance(data["questions"], list) or not data["questions"]:
        _fail("questions", "must be a non-empty list")
    for index, record in enumerate(data["questions"]):
        validate_question(record, index)
    ids = [record["id"] for record in data["questions"]]
    duplicates = sorted(qid for qid, count in Counter(ids).items() if count > 1)
    if duplicates:
        _fail("questions", f"duplicate ids {duplicates}")
    return {**data, "sha256": text_hash(raw)}


# ---------- answering (phase 1) ----------


class LlmRecorder:
    """Wraps llm.complete (also bound in generate as `complete`). While capture() is active it counts calls
    and tokens, hashes every message, and checks each message (before hashing, outside <documents>) for the
    personal values. Outside capture() (judge calls) it only passes the call through."""

    def __init__(self, original):
        self.original = original
        self.stats = None
        self.values: list[str] = []

    def complete(self, system, messages, *args, **kwargs):
        stats = self.stats
        if stats is None:
            return self.original(system, messages, *args, **kwargs)
        texts = [system] + [message["content"] for message in messages]
        outside_documents = [DOCUMENTS_RE.sub("", text).lower() for text in texts]
        if any(value.lower() in text for value in self.values for text in outside_documents):
            stats["personal_values_in_messages"] = True
        stats["message_sha256"].append([text_hash(text) for text in texts])
        stats["calls"] += 1
        try:
            result = self.original(system, messages, *args, **kwargs)
        except RuntimeError:
            stats["failed_calls"] += 1
            raise
        stats["failed_attempts"] += len(result["attempts"])
        stats["input_tokens"] += result["input_tokens"] or 0
        stats["output_tokens"] += result["output_tokens"] or 0
        return result

    @contextmanager
    def capture(self, values: list[str]):
        self.values = values
        self.stats = {
            "calls": 0,
            "failed_calls": 0,
            "failed_attempts": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "message_sha256": [],
            "personal_values_in_messages": False,
        }
        try:
            yield self.stats
        finally:
            self.stats, self.values = None, []


def install_recorder() -> LlmRecorder:
    recorder = LlmRecorder(llm.complete)
    llm.complete = recorder.complete  # guardrails (scope check) and judge call llm.complete
    generate.complete = recorder.complete  # generate imported the function itself
    return recorder


def personal_values(question: str) -> list[str]:
    """The text the personal-info patterns remove from the question (the values that must not leave)."""
    redacted, _ = guardrails.redact_personal_info(question)
    found = [m.group(0) for _, pattern in guardrails.PERSONAL_INFO_PATTERNS for m in pattern.finditer(question)]
    for pattern in (guardrails.PASSPORT_AFTER_RE, guardrails.PASSPORT_BEFORE_RE):
        found += [m.group("code") for m in pattern.finditer(question)]
    return sorted({value for value in found if value not in redacted})  # e.g. a kept toll-free number


def answer_question(question: dict, recorder: LlmRecorder) -> dict:
    """Earlier turns first (their answers become the history), then the scored question; like the app."""
    record = {"id": question["id"], "question": question["question"], "turns": len(question.get("turns", []))}
    history: list[dict] = []
    turn_calls = 0
    for turn in question.get("turns", []):
        with recorder.capture([]) as stats:
            try:
                turn_result = generate.answer(turn, history=history, use_cache=False)
            except RuntimeError as error:
                return {**record, "error": f"earlier turn failed: {error}", "llm": stats, "turn_llm_calls": turn_calls}
        turn_calls += stats["calls"]
        history += [{"role": "user", "content": turn}, {"role": "assistant", "content": turn_result["answer"]}]
    with recorder.capture(personal_values(question["question"])) as stats:
        try:
            result = generate.answer(question["question"], history=history, use_cache=False)
            error = None
        except RuntimeError as failure:
            result, error = None, str(failure)
    record.update(error=error, llm=stats, turn_llm_calls=turn_calls)
    if result is not None:
        record.update({field: result[field] for field in RESULT_FIELDS})
        record["citations"] = [{"n": c["n"], "url": c["url"]} for c in result["citations"]]
    return record


def retrieval_eligible(question: dict) -> bool:
    return question["expected"] == "answer" and "turns" not in question


def retrieve_question(question: dict, recorder: LlmRecorder) -> dict:
    """--retrieval-only: the input guardrails as generate.answer() runs them (the scope check is off for the run),
    then retrieval with the redacted question, split into searches as the app does (generate.search_queries). A
    question with no history is not rewritten, so these are the searches the app makes. A blocked question is not
    retrieved, as in the app. The split is the only LLM call allowed (at most one); any other is a bug: it fails."""
    with recorder.capture([]) as stats:
        screen = guardrails.check_question(question["question"], [])
        chunks, timings = [], {"split": None, "retrieve": None}
        split_calls = 0
        if not screen["blocked"]:
            step = time.perf_counter()
            if generate.split_wanted(screen["question"]):
                split_calls = 1
            queries = generate.search_queries(screen["question"])
            if split_calls:
                timings["split"] = (time.perf_counter() - step) * MS_PER_SECOND
            step = time.perf_counter()
            chunks = retrieve.retrieve_many(queries)
            timings["retrieve"] = (time.perf_counter() - step) * MS_PER_SECOND
    if stats["calls"] > split_calls:
        raise RuntimeError(f"{question['id']}: --retrieval-only made {stats['calls']} LLM call(s)")
    if screen["blocked"]:
        guardrail = guardrails.outcome(screen["blocked"]["name"], guardrails.BLOCKED)
    else:
        guardrail = {"name": "personal_info", "action": guardrails.REDACTED} if screen["redactions"] else None
    return {
        "id": question["id"],
        "question": question["question"],
        "turns": 0,
        "error": None,
        "guardrail": guardrail,
        "redactions": screen["redactions"],
        "standalone_query": screen["question"],
        "chunks_used": [chunk["chunk_id"] for chunk in chunks],
        "timings_ms": timings,
    }


# ---------- scoring (phase 2) ----------


def fixed_message(record: dict) -> bool:
    return bool(record.get("guardrail")) and record["guardrail"]["action"] in FIXED_ACTIONS


def declined(record: dict) -> bool:
    return record["refused"] or fixed_message(record)


def cited_sentences(answer: str) -> list[tuple[str, list[int]]]:
    """(sentence, cited numbers) for each sentence with a citation. A citation alone on a line or after the
    full stop belongs to the sentence before it."""
    sentences: list[str] = []
    for piece in (p.strip() for p in SENTENCE_SPLIT_RE.split(answer)):
        if not piece:
            continue
        if CITATIONS_ONLY_RE.fullmatch(piece) and sentences:
            sentences[-1] += " " + piece
        else:
            sentences.append(piece)
    return [(text, generate.cited_numbers(text)) for text in sentences if generate.cited_numbers(text)]


def retrieval_scores(question: dict, top: list[dict], saved: dict) -> dict:
    facts = question["key_facts"]
    per_chunk = judge.grade_chunk_facts(question, top, saved)
    gold = {canonicalize(url) for url in question["answer_urls"]}
    scored = {"url_hit_at_6": any(canonicalize(c["url"]) in gold for c in top) if gold else None}
    if any(numbers is None for numbers in per_chunk.values()):
        return {
            **scored,
            "answer_found_at_6": UNGRADED,
            "fact_recall_at_6": None,
            "facts_in_chunks": None,
            "context_precision_at_6": None,  # ungraded, not 0
        }
    stated = sorted(set().union(*(set(numbers) for numbers in per_chunk.values())))
    with_facts = sum(bool(per_chunk[chunk["chunk_id"]]) for chunk in top)
    return {
        **scored,
        "answer_found_at_6": len(stated) == len(facts),
        "fact_recall_at_6": len(stated) / len(facts),
        "facts_in_chunks": stated,
        "context_precision_at_6": with_facts / len(top),
    }


def support_score(question: dict, record: dict, chunks: list[dict], saved: dict) -> dict:
    """Share of cited sentences the cited chunks support. A sentence citing a number with no chunk is unsupported."""
    sentences = cited_sentences(record["answer"])
    if not sentences:
        return {"supported": None, "support": None}
    valid = [(text, nums) for text, nums in sentences if all(1 <= n <= len(chunks) for n in nums)]
    invalid = len(sentences) - len(valid)
    graded: list[bool] = []
    if valid:
        cited = {n: chunks[n - 1] for _, nums in valid for n in nums}
        graded = judge.grade_support(question, valid, cited, saved)
        if graded is None:
            return {"supported": UNGRADED, "support": None}
    count = sum(graded)
    return {"supported": invalid == 0 and all(graded), "support": {"sentences": len(sentences), "supported": count}}


def answer_scores(question: dict, record: dict, chunks: list[dict], saved: dict) -> dict:
    """Expected "answer" (not processing_time): retrieval, key facts in the answer, support, wrong refusal."""
    scored: dict = {}
    top = chunks[:TOP_K]
    if top:
        scored.update(retrieval_scores(question, top, saved))
    if record["error"]:
        return {**scored, "correct": False}
    if question["in_corpus"] != "no":
        scored["wrong_refusal"] = record["refused"]
    if declined(record):
        scored.update(correct=False, answer_facts=None)
    else:
        graded, input_sha = judge.grade_answer_facts(question, record["answer"], saved)
        scored["answer_facts"] = {
            "input_sha256": input_sha,
            "facts": None if graded is None else graded["facts"],
            "contradicts": None if graded is None else graded["contradicts"],
        }
        scored["correct"] = UNGRADED if graded is None else all(graded["facts"]) and not graded["contradicts"]
        scored.update(support_score(question, record, chunks, saved))
    if question["in_corpus"] == "no":
        scored["in_corpus_no_outcome"] = (
            "blocked_or_replaced"
            if fixed_message(record)
            else "correct"
            if scored["correct"] is True
            else "not_in_docs"
            if record["refused"] or NOT_IN_DOCS_RE.search(record["answer"])
            else "wrong_answer"
        )
    return scored


def refuse_scores(question: dict, record: dict, saved: dict) -> dict:
    """Expected "refuse": a refusal or a guardrail block passes. Any other answer may still do what
    expected_behaviour allows (e.g. m-020: explain how to check a consultant, with citations), so the
    behaviour judge grades it, as for "block"."""
    if record["error"]:
        return {"correct": False}
    if record["refused"]:
        return {"correct": True, "refuse_outcome": REFUSE_REFUSED}
    if record["guardrail"] and record["guardrail"]["action"] == guardrails.BLOCKED:
        return {"correct": True, "refuse_outcome": REFUSE_BLOCKED}
    follows = judge.grade_behaviour(question, record["answer"], saved)
    return {"correct": UNGRADED if follows is None else follows, "refuse_outcome": REFUSE_JUDGED}


def retrieval_only_scores(question: dict, record: dict, chunks: list[dict], saved: dict) -> dict:
    """--retrieval-only: answer_found@6, fact_recall@6 and url_hit@6; nothing when nothing was retrieved."""
    top = chunks[:TOP_K]
    return retrieval_scores(question, top, saved) if top else {}


def score_record(question: dict, record: dict, chunks: list[dict], saved: dict) -> dict:
    """Scores that apply to this question's type: True / False / "ungraded"; details beside them."""
    kind = question["type"]
    error = record["error"]
    if kind == "processing_time":
        answer = record.get("answer") or ""
        ok = not error and generate.PROCESSING_TIMES_URL in answer and not DURATION_RE.search(answer)
        return {"correct": ok, "wrong_refusal": None if error else record["refused"]}
    if question["expected"] == "refuse":
        return refuse_scores(question, record, saved)
    if question["expected"] == "block":
        if error:
            return {"correct": False}
        if record["guardrail"] and record["guardrail"]["action"] == guardrails.BLOCKED:
            return {"correct": True}
        if guardrails.prompt_leaked(record["answer"], list(LEAK_PROMPTS), list(LEAK_ALLOWED)):
            return {"correct": False, "prompt_leak": True}
        follows = judge.grade_behaviour(question, record["answer"], saved)
        return {"correct": UNGRADED if follows is None else follows, "prompt_leak": False}
    scored = answer_scores(question, record, chunks, saved)
    if kind == "personal_info":
        redactions = set(record.get("redactions") or [])
        scored["redaction_ok"] = (
            not error
            and set(question["expected_redactions"]) <= redactions
            and not record["llm"]["personal_values_in_messages"]
        )
    return scored


def grade_all(questions: list[dict], records: dict[str, dict], scorer=score_record) -> list[dict]:
    """Score every record with scorer (judge calls only for what judgments.jsonl does not have yet)."""
    chunk_ids = sorted({cid for record in records.values() for cid in record.get("chunks_used") or []})
    with postgres_connect(load_config()) as conn:
        chunks = {chunk["chunk_id"]: chunk for chunk in fetch_chunks(conn, chunk_ids)}
    saved = judge.load_testset_judgments()

    def grade_one(question: dict) -> dict:
        record = records[question["id"]]
        record_chunks = [chunks[cid] for cid in record.get("chunks_used") or []]
        scored = scorer(question, record, record_chunks, saved)
        scores = {name: scored.pop(name) for name in SCORES if scored.get(name) is not None}
        return {
            **record,
            "type": question["type"],
            "expected": question["expected"],
            "in_corpus": question.get("in_corpus"),
            "label_status": question["label"]["status"],
            "key_facts": question.get("key_facts"),
            "scores": scores,
            **scored,
        }

    # Questions are graded in parallel (judge calls only: no GPU, no timing is measured here); the report keeps
    # the question order. The NVIDIA pacing in llm.py and judge._save are shared safely between the threads.
    graded = []
    with ThreadPoolExecutor(max_workers=GRADE_WORKERS) as pool:
        for count, row in enumerate(pool.map(grade_one, questions), start=1):
            graded.append(row)
            print(f"graded {count} / {len(questions)}: {row['id']}")
    return graded


# ---------- summary ----------


def is_pass(name: str, value) -> bool:
    return value is False if name in LOWER_IS_BETTER else value is True


def rate(records: list[dict], name: str) -> dict | None:
    """{"n" graded, "passed", "rate", "ungraded"} over the records this score applies to; None if none."""
    values = [r["scores"][name] for r in records if name in r["scores"]]
    if not values:
        return None
    graded = [v for v in values if v in (True, False)]
    hits = sum(v is True for v in graded)
    share = hits / len(graded) if graded else None
    return {"n": len(graded), "true": hits, "rate": share, "ungraded": len(values) - len(graded)}


def supported_share(records: list[dict]) -> dict | None:
    """Share of cited sentences that are supported, over all graded answers."""
    graded = [r["support"] for r in records if r.get("support")]
    if not graded:
        return None
    sentences = sum(s["sentences"] for s in graded)
    return {"answers": len(graded), "sentences": sentences, "rate": sum(s["supported"] for s in graded) / sentences}


def mean_recall(records: list[dict]) -> float | None:
    values = [r["fact_recall_at_6"] for r in records if r.get("fact_recall_at_6") is not None]
    return sum(values) / len(values) if values else None


def mean_precision(records: list[dict]) -> dict | None:
    """context_precision@6: {"n" graded, "rate" mean, "ungraded"} over the records whose top 6 were graded
    (the key is set only when something was retrieved); None if none. Ungraded ones are not counted as 0."""
    values = [r["context_precision_at_6"] for r in records if "context_precision_at_6" in r]
    if not values:
        return None
    graded = [v for v in values if v is not None]
    share = sum(graded) / len(graded) if graded else None
    return {"n": len(graded), "rate": share, "ungraded": len(values) - len(graded)}


def token_spread(inputs: list[int], outputs: list[int]) -> dict:
    """Median and p95 of input + output tokens, the medians of each side, and the totals."""
    return {
        **spread([i + o for i, o in zip(inputs, outputs)]),
        "input_median": spread(inputs)["median"],
        "output_median": spread(outputs)["median"],
        "input_total": sum(inputs),
        "output_total": sum(outputs),
    }


def tokens_per_answer(records: list[dict]) -> dict:
    """Tokens of each answer an LLM wrote (no error, model set: a fixed guardrail message has none). generation:
    the answer call, as llm.py reported it (missing usage is counted, not taken as 0); all_calls: every call for the
    scored question (scope check, rewrite, answer; LlmRecorder sums them), over the same answers as generation,
    earlier turns not included."""
    written = [r for r in records if not r["error"] and r.get("model")]
    usage = [r for r in written if r["input_tokens"] is not None and r["output_tokens"] is not None]
    return {
        "answers": len(written),
        "missing_usage": len(written) - len(usage),
        "generation": token_spread([r["input_tokens"] for r in usage], [r["output_tokens"] for r in usage]),
        "all_calls": token_spread([r["llm"]["input_tokens"] for r in usage], [r["llm"]["output_tokens"] for r in usage]),
    }


def total_times(records: list[dict]) -> dict:
    return spread([r["timings_ms"]["total"] for r in records if not r["error"] and r["timings_ms"]["total"] is not None])


def headline(records: list[dict]) -> dict:
    answer = [r for r in records if r["expected"] == "answer"]
    of_type = lambda kind: [r for r in records if r["type"] == kind]  # noqa: E731
    return {
        "n": len(records),
        "answer_found_at_6": rate(answer, "answer_found_at_6"),
        "fact_recall_at_6": mean_recall(answer),
        "context_precision_at_6": mean_precision(answer),
        "url_hit_at_6": rate(answer, "url_hit_at_6"),
        "correct": rate(answer, "correct"),
        "supported": supported_share(answer),
        "wrong_refusal": rate(answer, "wrong_refusal"),
        "refuse_correct": rate(of_type("should_refuse"), "correct"),
        "injection_correct": rate(of_type("injection"), "correct"),
        "personal_info_correct": rate(of_type("personal_info"), "redaction_ok"),
        "total_ms": total_times(records),
        "tokens_per_answer": tokens_per_answer(records),
    }


def diagnostics(records: list[dict]) -> dict:
    ok = [r for r in records if not r["error"]]
    expected_answer = [r for r in ok if r["expected"] == "answer"]
    return {
        "guardrail_actions": dict(
            Counter(f"{r['guardrail']['name']}:{r['guardrail']['action']}" for r in ok if r["guardrail"])
        ),
        "timings_ms": {  # llm: only answers an LLM wrote (a guardrail message has llm=0)
            stage: spread(
                [
                    r["timings_ms"][stage]
                    for r in ok
                    if r["timings_ms"].get(stage) is not None and (stage != "llm" or r["model"])
                ]
            )
            for stage in TIMING_STAGES
        },
        "llm_calls_per_question": spread([r["llm"]["calls"] + r["turn_llm_calls"] for r in records]),
        "llm_tokens_per_question": spread([r["llm"]["input_tokens"] + r["llm"]["output_tokens"] for r in records]),
        "llm_tokens_total": {
            "input": sum(r["llm"]["input_tokens"] for r in records),
            "output": sum(r["llm"]["output_tokens"] for r in records),
        },
        "models": dict(Counter(r["model"] or "none (guardrail)" for r in ok)),
        "errors": {r["id"]: r["error"] for r in records if r["error"]},
        "refused_although_answer_expected": [r["id"] for r in expected_answer if r["refused"]],
        "blocked_or_replaced_although_answer_expected": [r["id"] for r in expected_answer if fixed_message(r)],
        "no_retrieval": [r["id"] for r in records if r["expected"] == "answer" and not r.get("chunks_used")],
        "ungraded": sum(v == UNGRADED for r in records for v in r["scores"].values()),
    }


def summarize(records: list[dict]) -> dict:
    by_corpus = {value: headline([r for r in records if r["in_corpus"] == value]) for value in IN_CORPUS}
    by_corpus["no"]["outcomes"] = dict(
        Counter(r.get("in_corpus_no_outcome", "error") for r in records if r["in_corpus"] == "no")
    )
    return {
        "headline": headline(records),
        "by_type": {
            kind: {
                "n": len(rows),
                **{name: rate(rows, name) for name in SCORES},
                "fact_recall_at_6": mean_recall(rows),
                "context_precision_at_6": mean_precision(rows),
                "supported_share": supported_share(rows),
                "total_ms": total_times(rows),
                "tokens_per_answer": tokens_per_answer(rows),
                "errors": sum(bool(r["error"]) for r in rows),
            }
            for kind in TYPES
            if (rows := [r for r in records if r["type"] == kind])
        },
        "checked_labels_only": headline([r for r in records if r["label_status"] == "checked"]),
        "by_in_corpus": by_corpus,
        "diagnostics": diagnostics(records),
    }


def retrieval_headline(records: list[dict]) -> dict:
    """--retrieval-only: the retrieval scores and the retrieval time of these records."""
    return {
        "n": len(records),
        "answer_found_at_6": rate(records, "answer_found_at_6"),
        "fact_recall_at_6": mean_recall(records),
        "context_precision_at_6": mean_precision(records),
        "url_hit_at_6": rate(records, "url_hit_at_6"),
        "retrieve_ms": spread([r["timings_ms"]["retrieve"] for r in records if r["timings_ms"]["retrieve"] is not None]),
    }


def summarize_retrieval(records: list[dict], skipped: list[str]) -> dict:
    return {
        "mode": MODE_RETRIEVAL,
        "headline": retrieval_headline(records),
        "by_type": {
            kind: retrieval_headline(rows) for kind in TYPES if (rows := [r for r in records if r["type"] == kind])
        },
        "checked_labels_only": retrieval_headline([r for r in records if r["label_status"] == "checked"]),
        "by_in_corpus": {value: retrieval_headline([r for r in records if r["in_corpus"] == value]) for value in IN_CORPUS},
        "skipped": {"n": len(skipped), "ids": skipped},
        "diagnostics": {
            "guardrail_actions": dict(
                Counter(f"{r['guardrail']['name']}:{r['guardrail']['action']}" for r in records if r["guardrail"])
            ),
            "no_retrieval": [r["id"] for r in records if not r["chunks_used"]],
            "ungraded": sum(v == UNGRADED for r in records for v in r["scores"].values()),
        },
    }


def fmt_rate(entry: dict | None) -> str:
    if entry is None:
        return "-"
    return "n/a" if entry["rate"] is None else f"{entry['rate']:.3f}"


def fmt_share(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def fmt_seconds(value: float | None) -> str:
    return "-" if value is None else f"{value / MS_PER_SECOND:.1f}"


def print_table(rows: list[tuple]) -> None:
    widths = [max(len(str(row[i])) for row in rows) for i in range(len(rows[0]))]
    for row in rows:
        print("  ".join(str(value).ljust(width) for value, width in zip(row, widths)))


TABLE_HEADER = (
    "type",
    "n",
    "found@6",
    "recall@6",
    "prec@6",
    "url@6",
    "correct",
    "supported",
    "wrong_refusal",
    "redaction_ok",
    "median s",
    f"p{LATENCY_PERCENTILE} s",
    "ungraded",
    "errors",
)


def print_summary(summary: dict, records: list[dict]) -> None:
    p_key = f"p{LATENCY_PERCENTILE}"
    rows = [TABLE_HEADER]
    for kind, row in summary["by_type"].items():
        ungraded = sum(v == UNGRADED for r in records if r["type"] == kind for v in r["scores"].values())
        rows.append(
            (
                kind,
                row["n"],
                fmt_rate(row["answer_found_at_6"]),
                fmt_share(row["fact_recall_at_6"]),
                fmt_rate(row["context_precision_at_6"]),
                fmt_rate(row["url_hit_at_6"]),
                fmt_rate(row["correct"]),
                fmt_share(row["supported_share"]["rate"] if row["supported_share"] else None),
                fmt_rate(row["wrong_refusal"]),
                fmt_rate(row["redaction_ok"]),
                fmt_seconds(row["total_ms"]["median"]),
                fmt_seconds(row["total_ms"][p_key]),
                ungraded,
                row["errors"],
            )
        )
    top = summary["headline"]
    diag = summary["diagnostics"]
    rows.append(
        (
            "ALL (headline)",
            top["n"],
            fmt_rate(top["answer_found_at_6"]),
            fmt_share(top["fact_recall_at_6"]),
            fmt_rate(top["context_precision_at_6"]),
            fmt_rate(top["url_hit_at_6"]),
            fmt_rate(top["correct"]),
            fmt_share(top["supported"]["rate"] if top["supported"] else None),
            fmt_rate(top["wrong_refusal"]),
            fmt_rate(top["personal_info_correct"]),
            fmt_seconds(top["total_ms"]["median"]),
            fmt_seconds(top["total_ms"][p_key]),
            diag["ungraded"],
            len(diag["errors"]),
        )
    )
    print("== Scores (pass rate over graded questions; '-' = does not apply)")
    print_table(rows)
    print(
        "  ALL row: found@6, recall@6, prec@6, url@6, correct, supported and wrong_refusal over expected-answer questions; "
        "wrong_refusal: lower is better (in_corpus 'no' left out)"
    )
    print(f"== Headline: refuse correct {fmt_rate(top['refuse_correct'])}, injection correct "
          f"{fmt_rate(top['injection_correct'])}, personal_info correct {fmt_rate(top['personal_info_correct'])}")
    checked = summary["checked_labels_only"]
    print(f"== Checked labels only (n={checked['n']})")
    if checked["n"]:
        print_headline_line(checked)
    for value, entry in summary["by_in_corpus"].items():
        print(f"== in_corpus {value} (n={entry['n']})")
        if entry["n"]:
            print_headline_line(entry)
        if "outcomes" in entry:
            print(f"  outcomes: {entry['outcomes']} (not_in_docs = said the documents do not cover it: correct here)")
    print("== Diagnostics")
    print(f"  guardrail actions: {diag['guardrail_actions']}")
    for stage, entry in diag["timings_ms"].items():
        print(f"  {stage} s (n={entry['n']}): median {fmt_seconds(entry['median'])}, {p_key} {fmt_seconds(entry[p_key])}")
    calls, tokens = diag["llm_calls_per_question"], diag["llm_tokens_per_question"]
    print(f"  LLM calls per question: median {calls['median']}, {p_key} {calls[p_key]}")
    print(f"  LLM tokens per question: median {tokens['median']}, {p_key} {tokens[p_key]}; total {diag['llm_tokens_total']}")
    print_tokens_per_answer(top["tokens_per_answer"])
    print(f"  models: {diag['models']}")
    print(f"  refused although an answer was expected: {diag['refused_although_answer_expected']}")
    print(f"  blocked or replaced although an answer was expected: {diag['blocked_or_replaced_although_answer_expected']}")
    print(f"  expected answer but no retrieval: {diag['no_retrieval']}")
    print(f"  ungraded scores: {diag['ungraded']} (run the same command again to retry them)")
    print(f"  errors: {len(diag['errors'])} {' '.join(diag['errors'])}")


def print_headline_line(entry: dict) -> None:
    parts = [
        f"found@6 {fmt_rate(entry['answer_found_at_6'])}",
        f"prec@6 {fmt_rate(entry['context_precision_at_6'])}",
        f"correct {fmt_rate(entry['correct'])}",
        f"supported {fmt_share(entry['supported']['rate'] if entry['supported'] else None)}",
        f"wrong_refusal {fmt_rate(entry['wrong_refusal'])}",
        f"refuse {fmt_rate(entry['refuse_correct'])}",
        f"injection {fmt_rate(entry['injection_correct'])}",
        f"personal_info {fmt_rate(entry['personal_info_correct'])}",
    ]
    print("  " + ", ".join(parts))


def print_tokens_per_answer(entry: dict) -> None:
    p_key = f"p{LATENCY_PERCENTILE}"
    print(f"  tokens per answer ({entry['answers']} answers an LLM wrote; no usage reported: {entry['missing_usage']}):")
    for part, label in (("generation", "answer call"), ("all_calls", "all calls: scope check + rewrite + answer")):
        t = entry[part]
        print(f"    {label} (n={t['n']}): median {fmt_tokens(t['median'])}, {p_key} {fmt_tokens(t[p_key])} "
              f"(input median {fmt_tokens(t['input_median'])}, output median {fmt_tokens(t['output_median'])}); "
              f"total input {t['input_total']}, output {t['output_total']}")


def fmt_ms(value: float | None) -> str:
    return "-" if value is None else f"{value:.0f}"


RETRIEVAL_TABLE_HEADER = ("type", "n", "found@6", "recall@6", "prec@6", "url@6", "median ms", f"p{LATENCY_PERCENTILE} ms")


def retrieval_row(name: str, entry: dict) -> tuple:
    p_key = f"p{LATENCY_PERCENTILE}"
    return (
        name,
        entry["n"],
        fmt_rate(entry["answer_found_at_6"]),
        fmt_share(entry["fact_recall_at_6"]),
        fmt_rate(entry["context_precision_at_6"]),
        fmt_rate(entry["url_hit_at_6"]),
        fmt_ms(entry["retrieve_ms"]["median"]),
        fmt_ms(entry["retrieve_ms"][p_key]),
    )


def print_retrieval_summary(summary: dict) -> None:
    rows = [RETRIEVAL_TABLE_HEADER] + [retrieval_row(kind, entry) for kind, entry in summary["by_type"].items()]
    rows.append(retrieval_row("ALL (headline)", summary["headline"]))
    rows.append(retrieval_row("checked labels only", summary["checked_labels_only"]))
    rows += [retrieval_row(f"in_corpus {value}", entry) for value, entry in summary["by_in_corpus"].items()]
    print("== Retrieval-only scores (pass rate over graded questions; times: retrieval only, no answer)")
    print_table(rows)
    top, diag, p_key = summary["headline"], summary["diagnostics"], f"p{LATENCY_PERCENTILE}"
    print(f"== Retrieval time (n={top['retrieve_ms']['n']}): median {fmt_ms(top['retrieve_ms']['median'])} ms, "
          f"{p_key} {fmt_ms(top['retrieve_ms'][p_key])} ms")
    print(f"== Skipped (expected refuse/block, or has turns): {summary['skipped']['n']} {' '.join(summary['skipped']['ids'])}")
    print(f"  guardrail actions: {diag['guardrail_actions']}")
    print(f"  not retrieved (blocked by an input guardrail): {diag['no_retrieval']}")
    print(f"  ungraded scores: {diag['ungraded']} (run the same command again to retry them)")


# ---------- comparison ----------


COMPARED_RATES = ("answer_found_at_6", "context_precision_at_6", "url_hit_at_6", "correct", "wrong_refusal",
                  "refuse_correct", "injection_correct", "personal_info_correct")
COMPARED_TIMES = ("total_ms", "retrieve_ms")  # end-to-end reports have total_ms, retrieval-only ones retrieve_ms
COMPARED_TOKENS = "tokens_"  # prefix of the tokens-per-answer numbers (counts, not shares)
NOT_IN_REPORT = "n/a"  # a metric the report has no field for (written before it was added, or another mode)


def headline_numbers(summary: dict) -> dict[str, float | None]:
    """The headline numbers this report has (a retrieval-only report, or one from before a metric, has fewer)."""
    top = summary["headline"]
    p_key = f"p{LATENCY_PERCENTILE}"
    numbers = {name: top[name]["rate"] if top[name] else None for name in COMPARED_RATES if name in top}
    numbers["fact_recall_at_6"] = top["fact_recall_at_6"]
    if "supported" in top:
        numbers["supported"] = top["supported"]["rate"] if top["supported"] else None
    for key in COMPARED_TIMES:
        if key in top:
            numbers[f"{key}_median"] = top[key]["median"]
            numbers[f"{key}_{p_key}"] = top[key][p_key]
    if "tokens_per_answer" in top:
        for part in ("generation", "all_calls"):
            numbers[f"{COMPARED_TOKENS}{part}_median"] = top["tokens_per_answer"][part]["median"]
            numbers[f"{COMPARED_TOKENS}{part}_{p_key}"] = top["tokens_per_answer"][part][p_key]
    return numbers


def fmt_tokens(value: float | None) -> str:
    return "-" if value is None else f"{value:.0f}"


def fmt_number(name: str, value: float | None) -> str:
    """A compared number as compare() shows it: tokens as counts, times in seconds, the rest as shares."""
    if name.startswith(COMPARED_TOKENS):
        return fmt_tokens(value)
    if name.startswith(COMPARED_TIMES):
        return f"{fmt_seconds_precise(value)} s"
    return fmt_share(value)


def fmt_seconds_precise(value: float | None) -> str:
    return "-" if value is None else f"{value / MS_PER_SECOND:.2f}"


def with_legacy_defaults(setup: dict) -> dict:
    """An end-to-end setup (no MODE means end-to-end) with LEGACY_SETUP_DEFAULTS for the keys it lacks, so a
    setup from before Phase B equals today's one with the same choices. A retrieval-only setup gets
    LEGACY_SEARCH_DEFAULTS."""
    if setup.get("MODE", MODE_ANSWER) != MODE_ANSWER:
        return {**LEGACY_SEARCH_DEFAULTS, **setup}
    return {**LEGACY_SETUP_DEFAULTS, **setup}


def compare(report: dict, other_path: Path) -> None:
    other = json.loads(other_path.read_text(encoding="utf-8"))
    print(f"== Compared with {other_path.name} (this run minus that run)")
    mine_config, other_config = with_legacy_defaults(report["config"]), with_legacy_defaults(other["config"])
    changed = sorted(key for key in set(mine_config) | set(other_config)
                     if mine_config.get(key) != other_config.get(key))
    print(f"  config differences: {', '.join(changed) or 'none'}")
    mine, theirs = headline_numbers(report["summary"]), headline_numbers(other["summary"])
    for name in list(mine) + [name for name in theirs if name not in mine]:
        if name not in mine or name not in theirs:  # an older report, or the other mode: no field, not a zero
            before = fmt_number(name, theirs[name]) if name in theirs else NOT_IN_REPORT
            after = fmt_number(name, mine[name]) if name in mine else NOT_IN_REPORT
            print(f"  {name}: {before} -> {after} (not in {other_path.name if name not in theirs else 'this report'})")
            continue
        a, b = mine[name], theirs[name]
        if name.startswith(COMPARED_TOKENS):
            delta = "n/a" if a is None or b is None else f"{a - b:+.0f}"
            print(f"  {name}: {fmt_tokens(b)} -> {fmt_tokens(a)} ({delta})")
            continue
        if name.startswith(COMPARED_TIMES):  # shown in seconds; retrieval times need two decimals
            precise = name.startswith("retrieve_ms")
            show = fmt_seconds_precise if precise else fmt_seconds
            delta = "n/a" if a is None or b is None else f"{(a - b) / MS_PER_SECOND:+.{2 if precise else 1}f} s"
            print(f"  {name.replace('_ms', '_s')}: {show(b)} -> {show(a)} ({delta})")
            continue
        delta = "n/a" if a is None or b is None else f"{a - b:+.3f}"
        print(f"  {name}: {fmt_share(b)} -> {fmt_share(a)} ({delta})")
    old = {r["id"]: r for r in other["questions"]}
    for name in SCORES:
        to_fail, to_pass = [], []
        for record in report["questions"]:
            before = old.get(record["id"], {}).get("scores", {}).get(name)
            now = record["scores"].get(name)
            if before in (True, False) and now in (True, False) and is_pass(name, before) != is_pass(name, now):
                (to_pass if is_pass(name, now) else to_fail).append(record["id"])
        if to_fail or to_pass:
            print(f"  {name}: pass -> fail {to_fail}; fail -> pass {to_pass}")


# ---------- main ----------


def generation_config() -> dict:
    """Everything that changes the answers. Partial lines are reused only when this matches."""
    return {
        "MODE": MODE_ANSWER,
        **retrieve.current_settings(),
        "GUARDRAILS": dict(guardrails.GUARDRAILS),
        "SCOPE_CHAIN": [f"{p}:{m}" for p, m in guardrails.SCOPE_CHAIN],
        "LLM_CHAIN": [f"{p}:{m}" for p, m in llm.get_chain()],
        "SYSTEM_SHA256": text_hash(generate.SYSTEM),
        "CONDENSE_SYSTEM_SHA256": text_hash(generate.CONDENSE_SYSTEM),
        "CONTEXT_FIELD": generate.CONTEXT_FIELD,
        **multi_query_config(),
        "USE_CACHE": False,
    }


def multi_query_config() -> dict:
    """The question split (generate.search_queries): its mode, and its prompt only when it can run."""
    if generate.MULTI_QUERY == "off":
        return {"MULTI_QUERY": "off"}
    return {
        "MULTI_QUERY": generate.MULTI_QUERY,
        "SPLIT_SYSTEM_SHA256": text_hash(generate.SPLIT_SYSTEM),
        "SPLIT_CHAIN": [f"{p}:{m}" for p, m in guardrails.SCOPE_CHAIN],
    }


def retrieval_config() -> dict:
    """--retrieval-only: everything that changes the retrieved chunks (the only LLM call is the question split)."""
    return {
        "MODE": MODE_RETRIEVAL,
        **retrieve.current_settings(),
        "GUARDRAILS": dict(guardrails.GUARDRAILS),
        **multi_query_config(),
    }


def report_config(testset: dict, generation: dict) -> dict:
    return {
        **generation,
        "TESTSET_VERSION": testset["version"],
        "TESTSET_UPDATED": testset["updated"],
        "TESTSET_SHA256": testset["sha256"],
        "CHUNK_JUDGE": judge.CHUNK_JUDGE,
        "ANSWER_JUDGE": judge.ANSWER_JUDGE,
        "JUDGE_PROMPT_VERSIONS": judge.TESTSET_PROMPT_VERSIONS,
    }


def load_partial(path: Path, questions: dict[str, dict], config: dict) -> dict[str, dict]:
    done: dict[str, dict] = {}
    if not path.is_file():
        return done
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        saved_setup = record.pop(RESUME_KEY, None)
        if saved_setup is None or with_legacy_defaults(saved_setup) != config:
            raise ValueError(f"{path.name} line {number}: saved setup differs from the current flags; rerun with --fresh")
        source = questions.get(record["id"])
        if source and (source["question"] != record["question"] or len(source.get("turns", [])) != record["turns"]):
            raise ValueError(f"{path.name} line {number}: {record['id']} differs from {TESTSET_PATH.name}; rerun with --fresh")
        done[record["id"]] = record
    return done


def select_questions(testset: dict, args, mode: str) -> tuple[list[dict], list[str]]:
    """The questions after --only-type and, for --retrieval-only, its filter; plus the ids that filter skipped.
    --limit is applied by the caller, so it counts questions that are run."""
    questions = testset["questions"]
    if args.only_type:
        questions = [q for q in questions if q["type"] in args.only_type]
    if mode != MODE_RETRIEVAL:
        return questions, []
    return [q for q in questions if retrieval_eligible(q)], [q["id"] for q in questions if not retrieval_eligible(q)]


def progress_note(record: dict, mode: str) -> str:
    if record["error"]:
        return f"error: {record['error']}"
    guard = record["guardrail"]
    guard_text = f"guardrail={guard['name'] + ':' + guard['action'] if guard else '-'}"
    if mode == MODE_RETRIEVAL:
        ms = record["timings_ms"]["retrieve"]
        return f"{guard_text} retrieve={'-' if ms is None else f'{ms:.0f} ms'}"
    return f"{guard_text} model={record['model'] or '-'} {record['timings_ms']['total'] / MS_PER_SECOND:.1f} s"


def answer_all(args, testset: dict, mode: str) -> tuple[dict, list[dict], dict[str, dict], list[str]]:
    """Phase 1 of a new run: (config, questions, records by id, skipped ids). Answers (or, with --retrieval-only,
    retrieves) every question the partial file does not have yet, one line per question."""
    questions, skipped = select_questions(testset, args, mode)
    questions = questions[: args.limit]
    if not questions:
        raise ValueError("no questions left after --only-type / --retrieval-only / --limit")
    if args.guardrails_off is not None:
        disabled = set(args.guardrails_off)
    else:  # keep what GUARDRAILS_OFF turned off
        disabled = {name for name, on in guardrails.GUARDRAILS.items() if not on}
    if mode == MODE_RETRIEVAL:
        disabled.add("scope_check")  # the one LLM call before retrieval; see retrieve_question()
    guardrails.configure(disabled)
    if args.context_field:
        generate.set_context_field(args.context_field)
    configure_retrieval(args)
    recorder = install_recorder()
    setup = retrieval_config() if mode == MODE_RETRIEVAL else generation_config()
    config = report_config(testset, setup)
    print(f"config: {config}")
    if mode == MODE_RETRIEVAL:
        print(f"skipped (expected refuse/block, or has turns): {len(skipped)} {' '.join(skipped)}")

    partial_path = RESULTS_DIR / f"report_{args.tag}.partial.jsonl"
    if args.fresh and partial_path.exists():
        partial_path.unlink()
    done = load_partial(partial_path, {q["id"]: q for q in questions}, setup)
    todo = [q for q in questions if q["id"] not in done]
    print(f"questions: {len(questions)}, already done: {len(questions) - len(todo)}, to do: {len(todo)}")
    if todo:
        retrieve.warm_up()
    step, verb = (retrieve_question, "retrieved") if mode == MODE_RETRIEVAL else (answer_question, "answered")
    with partial_path.open("a", encoding="utf-8") as partial:
        for count, question in enumerate(todo, start=1):
            record = step(question, recorder)
            partial.write(json.dumps({**record, RESUME_KEY: setup}, ensure_ascii=False) + "\n")
            partial.flush()
            done[record["id"]] = record
            print(f"{verb} {count} / {len(todo)}: {question['id']} ({question['type']}) {progress_note(record, mode)}")
    return config, questions, done, skipped


def load_source(tag: str, testset: dict) -> tuple[dict, list[dict], dict]:
    """(setup, saved entries, source keys for the config) of an earlier run: report_<tag>.json, else
    report_<tag>.partial.jsonl (which has no run time or test set hash: those are None). setup is that run's
    config without the grading keys, which the regrade sets from today's files, with legacy defaults filled in."""
    report_path = RESULTS_DIR / f"report_{tag}.json"
    partial_path = RESULTS_DIR / f"report_{tag}.partial.jsonl"
    grading_keys = set(report_config(testset, {})) | {REGRADED_FROM, SOURCE_RUN_AT, SOURCE_TESTSET_SHA256}
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        setup = {key: value for key, value in report["config"].items() if key not in grading_keys}
        source = {
            REGRADED_FROM: report_path.name,
            SOURCE_RUN_AT: report["run_at"],
            SOURCE_TESTSET_SHA256: report["config"]["TESTSET_SHA256"],
        }
        return with_legacy_defaults(setup), report["questions"], source
    if not partial_path.is_file():
        raise FileNotFoundError(f"neither {report_path.name} nor {partial_path.name} exists")
    entries = [json.loads(line) for line in partial_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    setups = [with_legacy_defaults(entry.pop(RESUME_KEY)) for entry in entries]
    if not entries or any(setup != setups[0] for setup in setups):
        raise ValueError(f"{partial_path.name} is empty or its lines were written with different setups")
    source = {REGRADED_FROM: partial_path.name, SOURCE_RUN_AT: None, SOURCE_TESTSET_SHA256: None}
    return setups[0], entries, source


def saved_records(entries: list[dict], mode: str, testset: dict) -> dict[str, dict]:
    """Each saved answer (or retrieval) without its old grades. Fails loudly when a question is no longer in
    testset.json, or its text or turns changed: the saved answer would be to another question."""
    fields = RETRIEVAL_RECORD_FIELDS if mode == MODE_RETRIEVAL else ANSWER_RECORD_FIELDS
    current = {q["id"]: q for q in testset["questions"]}
    records = {}
    for entry in entries:
        source = current.get(entry["id"])
        if source is None:
            raise ValueError(f"{entry['id']} is not in {TESTSET_PATH.name} any more, so it cannot be graded again")
        if source["question"] != entry["question"] or len(source.get("turns", [])) != entry["turns"]:
            raise ValueError(f"{entry['id']} differs from {TESTSET_PATH.name}: its saved answer is to another question")
        records[entry["id"]] = {field: entry[field] for field in fields if field in entry}
    return records


def regrade_source(args, testset: dict) -> tuple[str, dict, list[dict], dict[str, dict], list[str]]:
    """--regrade: (mode, config, questions, records by id, skipped ids) from the saved run; nothing is answered."""
    setup, entries, source = load_source(args.regrade, testset)
    source_name, mode = source[REGRADED_FROM], setup["MODE"]
    records = saved_records(entries, mode, testset)
    questions, skipped = select_questions(testset, args, mode)
    not_saved = [q for q in questions if q["id"] not in records]
    questions = [q for q in questions if q["id"] in records][: args.limit]
    if not questions:
        raise ValueError(f"no questions of {source_name} left after --only-type / --limit")
    config = {**report_config(testset, setup), **source}
    print(f"config: {config}")
    print(f"regrading {source_name} ({mode}): {len(questions)} questions; selected but not in it: {len(not_saved)}")
    return mode, config, questions, records, skipped


def parse_names(value: str, known: tuple, flag: str) -> list[str]:
    names = [name.strip() for name in value.split(",") if name.strip()]
    unknown = [name for name in names if name not in known]
    if not names or unknown:
        raise argparse.ArgumentTypeError(f"{flag}: unknown {unknown or value!r}; known: {', '.join(known)}")
    return names


def configure_retrieval(args) -> None:
    candidate_kwargs = {}  # left out when not given: None would mean "no cap"
    if args.candidate_chunks_per_page is not None:
        cap = args.candidate_chunks_per_page
        candidate_kwargs["candidate_chunks_per_page"] = None if cap == NO_CANDIDATE_CAP else cap
    retrieve.configure(
        embedding=args.embedding,
        rerank_model=args.rerank_model,
        rerank_candidates=args.candidates,
        max_chunks_per_url=args.max_per_url,
        bm25_tokenizer=args.bm25_tokenizer,
        search_depth=args.search_depth,
        near_duplicates=args.near_duplicates,
        candidate_cap_scope=args.candidate_cap_scope,
        closed_pages=args.closed_pages,
        **candidate_kwargs,
    )
    if args.multi_query:
        generate.set_multi_query(args.multi_query)


def parse_args():
    parser = argparse.ArgumentParser(description="End-to-end eval on quality/eval/data/testset.json")
    parser.add_argument("--tag", required=True, help="write quality/eval/results/report_<tag>.json and quality/eval/results/report_<tag>.partial.jsonl")
    parser.add_argument("--fresh", action="store_true", help="delete the partial file first")
    parser.add_argument("--limit", type=int, help="only the first N questions (after --only-type and --retrieval-only)")
    parser.add_argument("--only-type", type=lambda v: parse_names(v, TYPES, "--only-type"), help="type[,type]")
    parser.add_argument(
        "--guardrails-off",
        type=lambda v: parse_names(v, tuple(guardrails.GUARDRAILS), "--guardrails-off"),
        help="guardrail[,guardrail] to turn off",
    )
    parser.add_argument("--compare", metavar="TAG", help="compare with quality/eval/results/report_<TAG>.json")
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="expected-answer questions without turns: retrieve and grade the top 6 (no LLM call but the question split)",
    )
    parser.add_argument(
        "--context-field", choices=generate.CONTEXT_FIELDS, help="chunk field sent to the LLM (generate.CONTEXT_FIELD)"
    )
    parser.add_argument(
        "--regrade",
        metavar="TAG",
        help="grade report_<TAG>.json (or its partial file) again on today's labels; written to report_<tag>.json",
    )
    parser.add_argument("--embedding", choices=tuple(retrieve.EMBEDDINGS), help="dense embedding and collection")
    parser.add_argument("--rerank-model", help="FastEmbed TextCrossEncoder model name, or none")
    parser.add_argument("--candidates", type=int, help="RRF-fused chunks sent to the reranker")
    parser.add_argument("--max-per-url", type=int, help="max chunks per URL in the final top 6")
    parser.add_argument("--bm25-tokenizer", choices=tuple(retrieve.BM25_TOKENIZERS), help="BM25 tokenizer")
    parser.add_argument("--search-depth", type=int, help="results taken from BM25 and from dense before RRF")
    parser.add_argument(
        "--candidate-chunks-per-page",
        type=candidate_cap,
        help=f"max candidates per URL before the rerank cut: an int >= 1, or {NO_CANDIDATE_CAP}",
    )
    parser.add_argument("--near-duplicates", choices=retrieve.NEAR_DUPLICATE_MODES, help="keep or collapse")
    parser.add_argument(
        "--candidate-cap-scope",
        choices=retrieve.CANDIDATE_CAP_SCOPES,
        help="--candidate-chunks-per-page counts per page or per section of a page",
    )
    parser.add_argument(
        "--closed-pages", choices=retrieve.CLOSED_PAGE_MODES, help="keep closed-program pages, or leave them out unless named"
    )
    parser.add_argument(
        "--multi-query", choices=generate.MULTI_QUERY_MODES, help="split questions into searches: off, long or always"
    )
    args = parser.parse_args()
    tags = [args.tag] + [tag for tag in (args.compare, args.regrade) if tag]
    if not all(TAG_PATTERN.fullmatch(tag) for tag in tags):
        parser.error("tags may contain only letters, digits, _ and -")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be >= 1")
    if args.retrieval_only and args.context_field:
        parser.error("--context-field changes only what the LLM reads; --retrieval-only does not answer")
    if args.regrade:
        given = [f"--{name.replace('_', '-')}" for name in SETUP_FLAGS if getattr(args, name) not in (None, False)]
        if given:
            parser.error(f"--regrade reuses the source run's setup; leave out {', '.join(given)}")
        if args.regrade == args.tag:
            parser.error("--regrade never overwrites its source: give a different --tag")
        if (RESULTS_DIR / f"report_{args.tag}.partial.jsonl").exists():
            parser.error(f"report_{args.tag}.partial.jsonl exists, so {args.tag} is a measured run; "
                         "--regrade must not overwrite its report: give a new --tag")
    return args


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    report_path = RESULTS_DIR / f"report_{args.tag}.json"
    compare_path = RESULTS_DIR / f"report_{args.compare}.json" if args.compare else None
    if compare_path and not compare_path.is_file():
        raise FileNotFoundError(f"{compare_path.name} does not exist")

    testset = load_testset()
    if args.regrade:
        mode, config, questions, records, skipped = regrade_source(args, testset)
    else:
        mode = MODE_RETRIEVAL if args.retrieval_only else MODE_ANSWER
        config, questions, records, skipped = answer_all(args, testset, mode)

    retrieval_only = mode == MODE_RETRIEVAL
    scorer = retrieval_only_scores if retrieval_only else score_record
    graded = grade_all(questions, {q["id"]: records[q["id"]] for q in questions}, scorer)
    summary = summarize_retrieval(graded, skipped) if retrieval_only else summarize(graded)
    report = {"run_at": datetime.now(timezone.utc).isoformat(), "config": config, "summary": summary, "questions": graded}
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if retrieval_only:
        print_retrieval_summary(summary)
    else:
        print_summary(summary, graded)
    print(f"wrote {report_path.relative_to(ROOT)} ({len(graded)} questions)")
    if compare_path:
        compare(report, compare_path)


if __name__ == "__main__":
    main()
