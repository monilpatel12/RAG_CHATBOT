"""DeepEval faithfulness and answer relevancy, graded by our answer judge (judge.ANSWER_JUDGE), on live answers or
on a run_testset.py report. No answer is written here. Runs in its own venv (requirements-eval.txt):

  .venv-eval\\Scripts\\python.exe quality\\eval\\run_deepeval.py --live [--sample 20]        grades go to live_questions
  .venv-eval\\Scripts\\python.exe quality\\eval\\run_deepeval.py --report TAG [--sample 20]  writes results/deepeval_<TAG>.json
  .venv-eval\\Scripts\\python.exe quality\\eval\\run_deepeval.py --self-test                 fake judge, no network

faithfulness: share of the answer's claims that the retrieved chunks agree with. Claims the chunks do not mention
count against it (penalize_ambiguous_claims; DeepEval ignores them by default), also in sentences with no citation,
which judge.py "supported" does not check. Claims are compared with the chunk text itself (see
chunk_faithfulness()). answer_relevancy: share of the answer's statements that are not
irrelevant to the question. Neither says the answer is correct: only testset.json has key facts.
4 judge calls per answer. An answer the judge gives no usable grades for is "ungraded", never 0.
"""

import argparse
import json
import logging
import os
import random
import re
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

# Before importing deepeval: no usage telemetry, and it must not read our .env.
os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "1"
os.environ["DEEPEVAL_DISABLE_DOTENV"] = "1"

EVAL_DIR = Path(__file__).resolve().parent
ROOT = EVAL_DIR.parents[1]  # project root (quality/eval/ is in quality/)
sys.path.insert(0, str(ROOT))

from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric  # noqa: E402
from deepeval.models import DeepEvalBaseLLM  # noqa: E402
from deepeval.test_case import LLMTestCase  # noqa: E402

import generate  # noqa: E402
import judge  # noqa: E402  (fixed judge chains, retries)
import live_log  # noqa: E402
from ingest import ServiceUnavailable, fetch_chunks, load_config, postgres_connect, text_hash  # noqa: E402

RESULTS_DIR = EVAL_DIR / "results"
DEFAULT_SAMPLE = 20
SAMPLE_SEED = 42  # --report: the same questions every time
GRADE_WORKERS = 4  # answers at once, each with 2 metrics side by side: 8 judge calls in flight, as in run_testset.py
LOWEST_SHOWN = 5
TAG_PATTERN = re.compile(r"[A-Za-z0-9_-]+")
METRICS = ("faithfulness", "answer_relevancy")
PASSING_VERDICT = "yes"
JUDGE_SYSTEM = "You are a careful evaluator. Return only the JSON the user asks for, with no other text."


class Ungraded(RuntimeError):
    """The judge gave no usable reply for this answer."""


class AnswerJudge(DeepEvalBaseLLM):
    """judge.ANSWER_JUDGE behind DeepEval's model interface: one fixed model, never one that writes answers."""

    def __init__(self) -> None:
        super().__init__(judge.ANSWER_JUDGE)

    def load_model(self):
        return self

    def get_model_name(self) -> str:
        return judge.ANSWER_JUDGE

    def generate(self, prompt: str, schema):
        def parse(text: str):
            return schema.model_validate(judge.load_json_reply(text))

        reply = judge.call_judge(judge.ANSWER_JUDGE_CHAIN, JUDGE_SYSTEM, prompt, parse, f"deepeval {schema.__name__}")
        if reply is None:
            raise Ungraded(schema.__name__)
        return reply

    async def a_generate(self, prompt: str, schema):
        return self.generate(prompt, schema)


# ---------- grading ----------


def chunk_faithfulness(**settings) -> FaithfulnessMetric:
    """DeepEval first has the judge rewrite the chunks as a list of "truths" and compares the claims with that list.
    Here the claims are compared with the chunks: a fact the rewrite drops would make a supported claim look
    unsupported, and the rewrite alone took qwen4 over 50 s for 6 chunks (Dec 25). Set on the instance, not in a
    subclass: DeepEval finds its prompts by class name."""
    metric = FaithfulnessMetric(penalize_ambiguous_claims=True, **settings)
    metric._generate_truths = lambda retrieval_context, multimodal: retrieval_context
    return metric


def score(name: str, metric, items: list[str]) -> tuple[float | None, list[dict]]:
    """(score, problems). None when the answer has nothing to grade: DeepEval would score that 1."""
    if not items:
        return None, []
    if len(metric.verdicts) != len(items):
        raise Ungraded(f"{len(metric.verdicts)} verdicts for {len(items)} {name} items")
    problems = [
        {"metric": name, "verdict": str(verdict.verdict), "text": item, "reason": verdict.reason or ""}
        for item, verdict in zip(items, metric.verdicts)
        if str(verdict.verdict) != PASSING_VERDICT
    ]
    return metric.score, problems


def grade(question: str, answer: str, chunks: list[dict], model: DeepEvalBaseLLM) -> dict:
    """Both scores, and every claim or statement that was not a plain "yes". The judge sees each chunk as the
    answering model saw it. eval_mode "llm": DeepEval's other modes call an outside service."""
    case = LLMTestCase(
        input=question,
        actual_output=answer,
        retrieval_context=[generate.format_chunk(n, chunk) for n, chunk in enumerate(chunks, start=1)],
    )
    settings = {"model": model, "eval_mode": "llm", "async_mode": False, "include_reason": False}
    faithfulness = chunk_faithfulness(**settings)
    relevancy = AnswerRelevancyMetric(**settings)
    with ThreadPoolExecutor(len(METRICS)) as pool:
        list(pool.map(lambda metric: metric.measure(case, _show_indicator=False), (faithfulness, relevancy)))
    faithful, unsupported = score("faithfulness", faithfulness, faithfulness.claims)
    relevant, off_topic = score("answer_relevancy", relevancy, relevancy.statements)
    return {"faithfulness": faithful, "answer_relevancy": relevant, "problems": unsupported + off_topic}


def grade_all(items: list[dict], model: DeepEvalBaseLLM, save=None) -> dict:
    """{item id: grades, or None when ungraded}. save(id, grades) runs as soon as an answer is graded."""

    def one(item: dict) -> dict | None:
        try:
            grades = grade(item["question"], item["answer"], item["chunks"], model)
        except Ungraded as error:
            print(f"ungraded {item['id']}: {error}")
            return None
        if save is not None:
            save(item["id"], grades)
        print(f"graded {item['id']}: " + ", ".join(f"{name} {fmt(grades[name])}" for name in METRICS))
        return grades

    with ThreadPoolExecutor(GRADE_WORKERS) as pool:
        return dict(zip([item["id"] for item in items], pool.map(one, items)))


# ---------- what to grade ----------


def with_chunks(items: list[dict]) -> list[dict]:
    """The items whose chunks are all still in Postgres, with "chunks" added. The rest are counted and left out."""
    kept = []
    with postgres_connect(load_config()) as conn:
        for item in items:
            try:
                kept.append({**item, "chunks": fetch_chunks(conn, item["chunk_ids"])})
            except ServiceUnavailable:
                raise
            except RuntimeError:  # fetch_chunks raises when a chunk_id is missing
                continue
    if len(kept) < len(items):
        print(f"left out, chunks no longer in Postgres: {len(items) - len(kept)}")
    return kept


def saw_these_chunks(record: dict, chunks: list[dict]) -> bool:
    """Whether the answering model was sent exactly this text (the report keeps the sha256 of each message)."""
    sent = {sha for call in record["llm"]["message_sha256"] for sha in call}
    return text_hash(generate.build_user_message(record["standalone_query"], chunks)) in sent


def report_items(report: dict, sample: int) -> list[dict]:
    """A fixed random sample of the report's written answers, only those whose chunks are unchanged since the run."""
    generate.set_context_field(report["config"]["CONTEXT_FIELD"])
    records = {
        record["id"]: record
        for record in report["questions"]
        if not record["error"]
        and record["expected"] == "answer"
        and live_log.outcome(record) == live_log.OUTCOME_ANSWERED
    }
    items = with_chunks(
        [
            {"id": qid, "question": r["standalone_query"], "answer": r["answer"], "chunk_ids": r["chunks_used"]}
            for qid, r in records.items()
        ]
    )
    same = [item for item in items if saw_these_chunks(records[item["id"]], item["chunks"])]
    print(f"answers in the report: {len(records)}, with unchanged chunks: {len(same)}")
    if not same:
        raise SystemExit("the corpus changed since this run: make a new report with run_testset.py first")
    return random.Random(SAMPLE_SEED).sample(same, min(sample, len(same)))


# ---------- output ----------


def fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def summarize(grades: dict) -> dict:
    graded = [entry for entry in grades.values() if entry is not None]
    summary = {"answers": len(grades), "ungraded": len(grades) - len(graded)}
    for name in METRICS:
        values = [entry[name] for entry in graded if entry[name] is not None]
        summary[name] = {"n": len(values), "mean": statistics.mean(values) if values else None}
    return summary


def print_summary(summary: dict, grades: dict) -> None:
    print(f"\njudge {judge.ANSWER_JUDGE}: {summary['answers']} answers, {summary['ungraded']} ungraded")
    for name in METRICS:
        scored = {key: entry[name] for key, entry in grades.items() if entry and entry[name] is not None}
        lowest = ", ".join(f"{key} {fmt(scored[key])}" for key in sorted(scored, key=scored.get)[:LOWEST_SHOWN])
        print(f"{name}: mean {fmt(summary[name]['mean'])} (n={summary[name]['n']}); lowest: {lowest or '-'}")


def run_live(sample: int) -> None:
    print(f"live questions kept: {live_log.outcome_counts()}")
    items = with_chunks(live_log.ungraded(sample))
    if not items:
        print("no ungraded live answers")
        return
    grades = grade_all(items, AnswerJudge(), lambda key, entry: live_log.save_grades(key, entry, judge.ANSWER_JUDGE))
    print_summary(summarize(grades), grades)
    print("read the lowest: .venv-gpu\\Scripts\\python.exe live_log.py --worst 10")


def run_report(tag: str, sample: int, fresh: bool) -> None:
    out_path = RESULTS_DIR / f"deepeval_{tag}.json"
    if out_path.exists() and not fresh:
        raise SystemExit(f"{out_path.name} exists; add --fresh to replace it")
    report = json.loads((RESULTS_DIR / f"report_{tag}.json").read_text(encoding="utf-8"))
    items = report_items(report, sample)
    grades = grade_all(items, AnswerJudge())
    summary = summarize(grades)
    config = {"SOURCE": f"report_{tag}.json", "SAMPLE": len(items), "SEED": SAMPLE_SEED, "JUDGE": judge.ANSWER_JUDGE}
    result = {"run_at": datetime.now(timezone.utc).isoformat(), "config": config, "summary": summary, "answers": grades}
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print_summary(summary, grades)
    print(f"wrote {out_path.relative_to(ROOT).as_posix()}")


# ---------- self-test ----------


class FakeJudge(AnswerJudge):
    """Scripted replies by schema. No reply for "Truths": chunk_faithfulness() must not ask for them."""

    def __init__(self, faithfulness: list[str], relevancy: list[str]) -> None:
        super().__init__()
        self.verdicts = {"faithfulness": faithfulness, "answer_relevancy": relevancy}

    def generate(self, prompt: str, schema):
        replies = {
            "Claims": {"claims": ["The fee is $50.", "It takes two weeks."]},
            "Statements": {"statements": ["The fee is $50.", "It takes two weeks."]},
        }
        if schema.__name__ == "Verdicts":
            metric = schema.__module__.split(".")[-2]  # deepeval.metrics.<metric>.schema
            reply = {"verdicts": [{"verdict": verdict, "reason": "scripted"} for verdict in self.verdicts[metric]]}
        else:
            reply = replies[schema.__name__]
        return schema.model_validate(reply)


SELF_TEST_CASES = [  # (name, faithfulness verdicts, relevancy verdicts, expected faithfulness, expected relevancy)
    ("all supported", ["yes", "yes"], ["yes", "yes"], 1.0, 1.0),
    ("claim not in the chunks counts against it", ["yes", "borderline"], ["yes", "yes"], 0.5, 1.0),
    ("contradicted claim", ["no", "yes"], ["yes", "yes"], 0.5, 1.0),
    ("irrelevant statement", ["yes", "yes"], ["yes", "no"], 1.0, 0.5),
    ("a missing verdict is ungraded, not a score", ["yes"], ["yes", "yes"], None, None),
]


def self_test() -> int:
    """Print each case; return the number of failures."""
    failures = 0
    for name, faithfulness, relevancy, *expected in SELF_TEST_CASES:
        item = {"id": name, "question": "What is the fee?", "answer": "It is $50 [1].",
                "chunks": generate.SELF_CHECK_CHUNKS}  # fmt: skip
        grades = grade_all([item], FakeJudge(faithfulness, relevancy))[name]
        got = [None, None] if grades is None else [grades[metric] for metric in METRICS]
        failures += got != expected
        print(f"{'PASS' if got == expected else 'FAIL'}  {name}: expected {expected}, got {got}")
    print(f"== {len(SELF_TEST_CASES) - failures} / {len(SELF_TEST_CASES)} passed")
    return failures


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser(description="DeepEval faithfulness and answer relevancy")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--live", action="store_true", help="grade ungraded live answers (live_log.py)")
    source.add_argument("--report", metavar="TAG", help="grade the answers in report_<TAG>.json")
    source.add_argument("--self-test", action="store_true", help="run the example table with a fake judge")
    parser.add_argument("--sample", type=int, default=DEFAULT_SAMPLE, help="answers to grade")
    parser.add_argument("--fresh", action="store_true", help="--report: replace an existing deepeval_<TAG>.json")
    args = parser.parse_args()
    if args.sample < 1:
        parser.error("--sample must be >= 1")
    if args.report is not None and not TAG_PATTERN.fullmatch(args.report):
        parser.error(f"--report must match {TAG_PATTERN.pattern}")
    if args.self_test:
        sys.exit(1 if self_test() else 0)
    if args.live:
        run_live(args.sample)
    else:
        run_report(args.report, args.sample, args.fresh)


if __name__ == "__main__":
    main()
