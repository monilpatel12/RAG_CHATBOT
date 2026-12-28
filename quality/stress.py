"""Stress test (Phase E2): retrieve() under concurrent threads with no LLM calls, and the app's rate limits
with the LLM replaced by a fake.

  stress.py --tag NAME [--threads 1,4,8] [--questions 50] [--retrieval-only | --rate-limits-only]

Retrieval: warm_up(), then WARM_UP_QUERIES unmeasured retrieve() calls, then for each thread count the same
N questions go through retrieve() on a thread pool of that size. Questions: the first N expected-"answer"
questions without "turns" in quality/eval/data/testset.json, in file order (the run_testset.py --retrieval-only
set). Per thread count: p50/p95 latency of the successful calls, throughput, errors (count, by type, the first
type and message), results that differ from the first thread count's (a thread-safety signal; GPU float noise
can also flip a near tie), and peak GPU memory from nvidia-smi, sampled in a background thread. nvidia-smi
reports the whole GPU (all processes): run it with no other GPU job.

Rate limits: app.py under Streamlit's AppTest with generate.answer_stream and retrieve.warm_up replaced by
fakes (no GPU, no network, no LLM). One session asks MAX_QUESTIONS_PER_MINUTE + 1 questions (the last must be
blocked); more sessions in the same process bring the process to MAX_QUESTIONS_PER_MINUTE_ALL, and one more
question from a new session must be blocked; after RATE_WINDOW_SECONDS (a shifted clock) both allow again.
The limits are read from app.py, not copied.

Writes quality/stress_<tag>.json and prints a short table. Logs never contain questions, answers or prompts.
Exit code 1 if a rate-limit check fails (retrieval errors are results, recorded in the file).
"""

import argparse
import ast
import json
import logging
import re
import subprocess
import sys
import threading
import time
import types
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

QUALITY_DIR = Path(__file__).resolve().parent
ROOT = QUALITY_DIR.parent
sys.path.insert(0, str(ROOT))

TESTSET_PATH = QUALITY_DIR / "eval" / "data" / "testset.json"
APP_PATH = ROOT / "app.py"
OUTPUT_PATTERN = "stress_{tag}.json"  # in quality/
TAG_PATTERN = re.compile(r"[A-Za-z0-9_-]+")

DEFAULT_THREADS = (1, 4, 8)
DEFAULT_QUESTIONS = 50
WARM_UP_QUERIES = 3  # unmeasured retrieve() calls after warm_up(): first CUDA runs at new input sizes are slow
P50, P95 = 50, 95
ERROR_MESSAGE_CHARS = 300

NVIDIA_SMI_COMMAND = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
NVIDIA_SMI_TIMEOUT_SECONDS = 10
GPU_SAMPLE_SECONDS = 0.25

# app.py names read with ast (literal assignments only); app.py itself is never imported here.
APP_CONSTANTS = (
    "MAX_QUESTIONS_PER_MINUTE",
    "MAX_QUESTIONS_PER_MINUTE_ALL",
    "RATE_WINDOW_SECONDS",
    "RATE_LIMIT_MESSAGE",
    "STATE_STORE",
)
FAKED_MODULES = ("generate", "retrieve", "live_log")
APPTEST_TIMEOUT_SECONDS = 30
WINDOW_MARGIN_SECONDS = 1  # the shifted clock goes this far past RATE_WINDOW_SECONDS
RATE_QUESTION = "rate limit check question {n}"  # fixed text, not eval data
FAKE_ANSWER = "Fake answer."
FAKE_MODEL = "fake-model"
FAKE_TOTAL_MS = 1.0

log = logging.getLogger("stress")


# ---------- questions ----------


def load_questions(limit: int) -> tuple[list[dict], dict]:
    """The first `limit` expected-"answer" questions without turns, in file order, and where they came from."""
    testset = json.loads(TESTSET_PATH.read_text(encoding="utf-8"))
    eligible = [
        {"id": q["id"], "question": q["question"]}
        for q in testset["questions"]
        if q["expected"] == "answer" and "turns" not in q
    ]
    if limit > len(eligible):
        raise ValueError(f"--questions {limit} but {TESTSET_PATH.name} has only {len(eligible)} eligible questions")
    for q in eligible[:limit]:
        if not isinstance(q["question"], str) or not q["question"].strip():
            raise ValueError(f"{q['id']}: empty question")
    source = {
        "file": TESTSET_PATH.relative_to(ROOT).as_posix(),
        "version": testset.get("version"),
        "rule": 'first N with expected "answer" and no "turns", file order',
        "eligible": len(eligible),
    }
    return eligible[:limit], source


# ---------- GPU memory ----------


def read_gpu_memory_mb() -> list[int]:
    """memory.used in MiB per GPU, whole device (all processes)."""
    output = subprocess.run(
        NVIDIA_SMI_COMMAND, capture_output=True, text=True, timeout=NVIDIA_SMI_TIMEOUT_SECONDS, check=True
    ).stdout
    values = [int(line.strip()) for line in output.splitlines() if line.strip()]
    if not values:
        raise RuntimeError("nvidia-smi printed no GPU")
    return values


def gpu_snapshot() -> dict:
    """One reading, or the error (a missing nvidia-smi is recorded, not fatal: retrieval may run on the CPU)."""
    try:
        return {"mb": read_gpu_memory_mb(), "error": None}
    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as error:
        return {"mb": None, "error": f"{type(error).__name__}: {error}"}


class GpuMemorySampler:
    """Reads nvidia-smi every GPU_SAMPLE_SECONDS in a background thread; keeps the peak per GPU."""

    def __init__(self) -> None:
        self.peak_mb: list[int] | None = None
        self.samples = 0
        self.error: str | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="gpu-sampler", daemon=True)

    def _sample(self) -> None:
        values = read_gpu_memory_mb()
        self.peak_mb = values if self.peak_mb is None else [max(a, b) for a, b in zip(self.peak_mb, values)]
        self.samples += 1

    def _try_sample(self) -> bool:
        """One reading; on failure the error is recorded (and reported) and sampling stops."""
        try:
            self._sample()
        except Exception as error:
            self.error = f"{type(error).__name__}: {error}"
            return False
        return True

    def _run(self) -> None:
        while self._try_sample() and not self._stop.wait(GPU_SAMPLE_SECONDS):
            pass

    def __enter__(self) -> "GpuMemorySampler":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()
        if self.error is None:
            self._try_sample()  # one reading at the end, so a short run still has one

    def result(self) -> dict:
        return {
            "peak_mb": self.peak_mb,
            "peak_mb_max": max(self.peak_mb) if self.peak_mb else None,
            "samples": self.samples,
            "error": self.error,
        }


# ---------- retrieval stress ----------


def percentile(values: list[float], pct: float) -> float | None:
    """Linear interpolation between closest ranks (numpy's default)."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * pct / 100
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def timed_call(retrieve_fn, question: dict) -> dict:
    """One retrieve() call: seconds, and the chunk_ids or the error (type and message, never the question)."""
    started = time.perf_counter()
    try:
        chunks = retrieve_fn(question["question"])
    except Exception as error:  # counted per type; the run goes on
        return {
            "id": question["id"],
            "seconds": time.perf_counter() - started,
            "chunk_ids": None,
            "error_type": type(error).__name__,
            "error_message": str(error)[:ERROR_MESSAGE_CHARS],
        }
    return {
        "id": question["id"],
        "seconds": time.perf_counter() - started,
        "chunk_ids": [chunk["chunk_id"] for chunk in chunks],
        "error_type": None,
        "error_message": None,
    }


def run_level(retrieve_fn, questions: list[dict], threads: int) -> tuple[dict, list[dict]]:
    """All questions on a pool of `threads` threads. Returns the summary and the per-call outcomes (in order)."""
    with GpuMemorySampler() as gpu:
        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=threads, thread_name_prefix=f"stress{threads}") as pool:
            outcomes = list(pool.map(lambda question: timed_call(retrieve_fn, question), questions))
        wall = time.perf_counter() - started
    ok_seconds = [o["seconds"] for o in outcomes if o["error_type"] is None]
    failed = [o for o in outcomes if o["error_type"] is not None]
    summary = {
        "threads": threads,
        "calls": len(outcomes),
        "ok": len(ok_seconds),
        "wall_seconds": wall,
        "throughput_per_second": len(ok_seconds) / wall if wall > 0 else None,
        "latency_seconds": {
            "p50": percentile(ok_seconds, P50),
            "p95": percentile(ok_seconds, P95),
            "max": max(ok_seconds) if ok_seconds else None,
        },
        "errors": {
            "count": len(failed),
            "by_type": dict(Counter(o["error_type"] for o in failed)),
            "first": {"id": failed[0]["id"], "type": failed[0]["error_type"], "message": failed[0]["error_message"]}
            if failed
            else None,
        },
        "empty_results": sum(1 for o in outcomes if o["chunk_ids"] == []),
        "gpu": gpu.result(),
        "per_call": [{"id": o["id"], "seconds": o["seconds"], "error_type": o["error_type"]} for o in outcomes],
    }
    return summary, outcomes


def compare_to_reference(outcomes: list[dict], reference: list[dict]) -> dict:
    """Questions whose chunk_ids differ from the reference run (both calls succeeded)."""
    differ = [
        o["id"]
        for o, ref in zip(outcomes, reference)
        if o["chunk_ids"] is not None and ref["chunk_ids"] is not None and o["chunk_ids"] != ref["chunk_ids"]
    ]
    return {"count": len(differ), "ids": differ}


def run_retrieval_stress(retrieve_fn, warm_up_fn, questions: list[dict], thread_counts: list[int]) -> dict:
    """warm_up_fn(), WARM_UP_QUERIES unmeasured calls, then one level per thread count. retrieve_fn and
    warm_up_fn are parameters so the logic can be checked with fakes."""
    before = gpu_snapshot()
    started = time.perf_counter()
    warm_up_fn()
    for question in questions[:WARM_UP_QUERIES]:
        retrieve_fn(question["question"])  # an error here is a setup problem: fail loudly
    warm_seconds = time.perf_counter() - started
    after = gpu_snapshot()
    log.info("warm-up done in %.1f s", warm_seconds)

    levels, reference = [], None
    for threads in thread_counts:
        log.info("%d thread(s), %d questions...", threads, len(questions))
        summary, outcomes = run_level(retrieve_fn, questions, threads)
        if reference is None:
            reference = outcomes
            summary["differs_from_first_level"] = None
        else:
            summary["differs_from_first_level"] = compare_to_reference(outcomes, reference)
        levels.append(summary)
        log.info("%d thread(s): %d ok, %d errors", threads, summary["ok"], summary["errors"]["count"])
    return {
        "warm_up_seconds": warm_seconds,
        "warm_up_queries": min(WARM_UP_QUERIES, len(questions)),
        "gpu_before_warm_up": before,
        "gpu_after_warm_up": after,
        "levels": levels,
    }


def real_retrieval(questions: list[dict], thread_counts: list[int]) -> dict:
    import retrieve  # here, so --rate-limits-only never loads the retrieval stack

    logging.getLogger("retrieve").setLevel(logging.WARNING)  # per-step lines would interleave across threads
    result = run_retrieval_stress(retrieve.retrieve, retrieve.warm_up, questions, thread_counts)
    result["settings"] = retrieve.current_settings()
    result["bm25_build_seconds"] = retrieve.bm25_build_seconds
    return result


# ---------- rate limits ----------


def app_constants() -> dict:
    """The rate-limit constants as written in app.py (module-level literal assignments)."""
    found = {}
    for node in ast.parse(APP_PATH.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in APP_CONSTANTS:
                found[node.targets[0].id] = ast.literal_eval(node.value)
    missing = [name for name in APP_CONSTANTS if name not in found]
    if missing:
        raise ValueError(f"app.py has no literal assignment for {missing}")
    return found


def fake_result(query: str) -> dict:
    """The shape app.py reads from generate.answer_stream's final event."""
    return {
        "answer": FAKE_ANSWER,
        "citations": [],
        "refused": False,
        "standalone_query": query,
        "guardrail": None,
        "model": FAKE_MODEL,
        "cache": None,
        "timings_ms": {"first_text": None, "total": FAKE_TOTAL_MS},
    }


class FakeTraceIdFilter(logging.Filter):
    """app.py's log format needs record.trace_id."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.trace_id = "-"
        return True


@contextmanager
def fake_app_modules(calls: list[int]):
    """generate, retrieve and live_log (it would write to Postgres) replaced in sys.modules while app.py runs;
    the originals are put back after."""
    saved = {name: sys.modules.get(name) for name in FAKED_MODULES}

    def answer_stream(query, history=None, chunks=None, use_cache=True):
        calls.append(1)
        yield fake_result(query)

    fake_generate = types.ModuleType("generate")
    fake_generate.answer_stream = answer_stream
    fake_generate.TraceIdFilter = FakeTraceIdFilter
    fake_retrieve = types.ModuleType("retrieve")
    fake_retrieve.warm_up = lambda: None
    fake_live_log = types.ModuleType("live_log")
    fake_live_log.RETENTION_DAYS = 0
    fake_live_log.record = lambda result: None
    sys.modules.update(generate=fake_generate, retrieve=fake_retrieve, live_log=fake_live_log)
    try:
        yield
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


@contextmanager
def shifted_clock(seconds: float):
    """time.monotonic() runs `seconds` ahead (app.py reads it through the time module)."""
    real = time.monotonic
    time.monotonic = lambda: real() + seconds
    try:
        yield
    finally:
        time.monotonic = real


class AppSession:
    """One browser session of app.py under AppTest, with the chat store pre-set (no browser bridge)."""

    counter = 0

    def __init__(self, constants: dict) -> None:
        from streamlit.testing.v1 import AppTest

        self.message = constants["RATE_LIMIT_MESSAGE"]
        self.app = AppTest.from_file(str(APP_PATH), default_timeout=APPTEST_TIMEOUT_SECONDS)
        self.app.session_state[constants["STATE_STORE"]] = {"active_id": None, "chats": []}
        self._run(self.app.run)

    def _run(self, run) -> None:
        run()
        if self.app.exception:
            raise RuntimeError(f"app.py raised under AppTest: {[e.value for e in self.app.exception]}")

    def ask(self) -> bool:
        """Ask one question; True if it was blocked by a rate limit."""
        AppSession.counter += 1
        self._run(self.app.chat_input[0].set_value(RATE_QUESTION.format(n=AppSession.counter)).run)
        return any(self.message in warning.value for warning in self.app.warning)


def check(checks: list[dict], ok: bool, label: str) -> None:
    checks.append({"ok": bool(ok), "check": label})


def fill_process(constants: dict, answered: int) -> tuple[int, int]:
    """Starting from `answered` questions already let through, new sessions ask (at most the session limit
    each) until the process limit is reached or a question is blocked. Returns the answered total and the
    number of new sessions."""
    per_session, per_process = constants["MAX_QUESTIONS_PER_MINUTE"], constants["MAX_QUESTIONS_PER_MINUTE_ALL"]
    sessions = 0
    while answered < per_process:
        session = AppSession(constants)
        sessions += 1
        for _ in range(min(per_session, per_process - answered)):
            if session.ask():
                return answered, sessions  # blocked too early
            answered += 1
    return answered, sessions


def run_rate_limit_checks() -> dict:
    """Session limit, process limit across sessions, and the window, with the LLM faked."""
    constants = app_constants()
    per_session = constants["MAX_QUESTIONS_PER_MINUTE"]
    per_process = constants["MAX_QUESTIONS_PER_MINUTE_ALL"]
    window = constants["RATE_WINDOW_SECONDS"]
    if per_process < per_session:
        raise ValueError(f"process limit {per_process} < session limit {per_session}: checks assume otherwise")
    calls: list[int] = []
    checks: list[dict] = []
    started = time.monotonic()
    with fake_app_modules(calls):
        first = AppSession(constants)
        blocked = [first.ask() for _ in range(per_session + 1)]
        check(checks, blocked == [False] * per_session + [True],
              f"one session: {per_session} answered, question {per_session + 1} blocked (got {blocked})")  # fmt: skip
        check(checks, len(calls) == per_session, f"blocked question never reached the LLM ({len(calls)} calls)")

        answered, sessions = fill_process(constants, answered=len(calls))  # what the app really let through
        check(checks, answered == per_process,
              f"process: {per_process} answered over {sessions} new sessions + the first (got {answered})")  # fmt: skip
        last = AppSession(constants)
        check(checks, last.ask(),
              f"process: question {per_process + 1} from a new session (session {sessions + 2}) blocked")  # fmt: skip
        check(checks, len(calls) == per_process, f"LLM calls = process limit ({len(calls)} of {per_process})")
        elapsed = time.monotonic() - started
        check(checks, elapsed < window, f"checks above ran inside one window ({elapsed:.1f} s < {window} s)")

        with shifted_clock(window + WINDOW_MARGIN_SECONDS):
            check(checks, not first.ask(), "after the window: the first session may ask again")
            check(checks, not AppSession(constants).ask(), "after the window: a new session may ask again")
    return {
        "app_constants": {name: constants[name] for name in APP_CONSTANTS if name != "STATE_STORE"},
        "fake_llm_calls": len(calls),
        "seconds": elapsed,
        "checks": checks,
        "passed": all(c["ok"] for c in checks),
    }


# ---------- output ----------


def print_retrieval_table(result: dict) -> None:
    print(f"\nwarm-up {result['warm_up_seconds']:.1f} s; GPU before {result['gpu_before_warm_up']['mb']} MiB, "
          f"after {result['gpu_after_warm_up']['mb']} MiB")  # fmt: skip
    print(f"{'threads':>7} {'ok':>4} {'errors':>6} {'p50 s':>7} {'p95 s':>7} {'q/s':>6} {'peak GPU MiB':>12} {'differ':>6}")
    for level in result["levels"]:
        lat = level["latency_seconds"]
        differ = level["differs_from_first_level"]
        print(
            f"{level['threads']:>7} {level['ok']:>4} {level['errors']['count']:>6} "
            f"{_fmt(lat['p50'], 3):>7} {_fmt(lat['p95'], 3):>7} {_fmt(level['throughput_per_second'], 2):>6} "
            f"{_fmt(level['gpu']['peak_mb_max'], 0):>12} {'-' if differ is None else differ['count']:>6}"
        )
        if level["errors"]["first"]:
            first = level["errors"]["first"]
            print(f"        first error: {first['type']}: {first['message']}")
        if level["gpu"]["error"]:
            print(f"        GPU sampling: {level['gpu']['error']}")


def print_rate_table(result: dict) -> None:
    print(f"\nrate limits ({result['fake_llm_calls']} fake LLM calls, {result['seconds']:.1f} s):")
    for item in result["checks"]:
        print(f"  {'PASS' if item['ok'] else 'FAIL'} {item['check']}")


def _fmt(value, digits: int) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def parse_threads(text: str) -> list[int]:
    try:
        counts = [int(part) for part in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"--threads must be comma-separated integers, got {text!r}")
    if any(n < 1 for n in counts) or len(set(counts)) != len(counts):
        raise argparse.ArgumentTypeError(f"--threads must be distinct integers >= 1, got {text!r}")
    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tag", required=True, help="output name: quality/stress_<tag>.json")
    parser.add_argument("--threads", type=parse_threads, default=list(DEFAULT_THREADS), help="e.g. 1,4,8")
    parser.add_argument("--questions", type=int, default=DEFAULT_QUESTIONS, help="questions per thread count")
    only = parser.add_mutually_exclusive_group()
    only.add_argument("--retrieval-only", action="store_true", help="skip the rate-limit checks")
    only.add_argument("--rate-limits-only", action="store_true", help="skip the retrieval stress run")
    args = parser.parse_args()
    if not TAG_PATTERN.fullmatch(args.tag):
        parser.error(f"--tag must match {TAG_PATTERN.pattern}")
    if args.questions < 1:
        parser.error("--questions must be >= 1")
    return args


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    log.setLevel(logging.INFO)
    logging.getLogger("ingest").setLevel(logging.INFO)  # the device each model runs on
    logging.getLogger("streamlit").setLevel(logging.ERROR)  # bare-mode "missing ScriptRunContext" warnings
    args = parse_args()
    report = {"tag": args.tag, "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}

    if not args.retrieval_only:
        report["rate_limits"] = run_rate_limit_checks()
        print_rate_table(report["rate_limits"])
    if not args.rate_limits_only:
        questions, source = load_questions(args.questions)
        report["retrieval"] = {
            "questions": source | {"n": len(questions), "ids": [q["id"] for q in questions]},
            "threads": args.threads,
            **real_retrieval(questions, args.threads),
        }
        print_retrieval_table(report["retrieval"])

    path = QUALITY_DIR / OUTPUT_PATTERN.format(tag=args.tag)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {path.relative_to(ROOT).as_posix()}")
    if "rate_limits" in report and not report["rate_limits"]["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
