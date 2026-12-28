"""Live question log in Postgres: the redacted questions the app answered, for quality/eval/run_deepeval.py --live.

The one place where questions and answers are kept on purpose (owner decision, Dec 25; the app tells users).
Rows are deleted after RETENTION_DAYS, by the next record() or --purge. Python logs still never hold their text.

  live_log.py --worst 10    the lowest-graded live answers, with what the judge found
  live_log.py --purge       delete rows older than RETENTION_DAYS
  live_log.py --clear       delete every row
"""

import argparse
import logging

import psycopg
from psycopg.types.json import Jsonb

from cache import corpus_version
from ingest import ServiceUnavailable, load_config, postgres_connect
from quality import guardrails

RETENTION_DAYS = 30  # app.py shows this number to users
OUTCOME_ANSWERED = "answered"  # the only outcome that is graded; the others are "refused", "blocked", "replaced"
OUTCOME_REFUSED = "refused"

CREATE_TABLE_SQL = """
    CREATE TABLE IF NOT EXISTS live_questions (
        id BIGSERIAL PRIMARY KEY,
        asked_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        question TEXT NOT NULL,
        answer TEXT NOT NULL,
        outcome TEXT NOT NULL,
        chunk_ids JSONB NOT NULL,
        model TEXT,
        corpus_version TEXT NOT NULL,
        faithfulness REAL,
        answer_relevancy REAL,
        problems JSONB,
        judge_model TEXT,
        graded_at TIMESTAMPTZ
    )
"""
CREATE_INDEX_SQL = "CREATE INDEX IF NOT EXISTS live_questions_asked_at_idx ON live_questions (asked_at)"
PURGE_SQL = "DELETE FROM live_questions WHERE asked_at <= now() - make_interval(days => %s)"
KEPT_SQL = "asked_at > now() - make_interval(days => %s)"  # expired rows are never read, even before a purge

log = logging.getLogger("live_log")

_table_ready = False


def _connect():
    global _table_ready
    conn = postgres_connect(load_config())
    if not _table_ready:
        conn.execute(CREATE_TABLE_SQL)
        conn.execute(CREATE_INDEX_SQL)
        conn.commit()
        _table_ready = True
    return conn


def outcome(result: dict) -> str:
    """"answered", "refused", or the guardrail action that gave a fixed message ("blocked", "replaced")."""
    guardrail = result["guardrail"]
    if guardrail and guardrail["action"] != guardrails.REDACTED:
        return guardrail["action"]
    return OUTCOME_REFUSED if result["refused"] else OUTCOME_ANSWERED


def record(result: dict) -> None:
    """Save an answer_stream() result and delete expired rows. A database problem is logged, never raised: the
    user already has the answer. Nothing is saved while the personal_info guardrail is off, because the
    question would not be redacted."""
    if not guardrails.enabled("personal_info"):
        log.warning("live question not saved: the personal_info guardrail is off")
        return
    row = (
        result["standalone_query"],
        result["answer"],
        outcome(result),
        Jsonb(result["chunks_used"]),
        result["model"],
        corpus_version(),
    )
    try:
        with _connect() as conn:
            conn.execute(
                "INSERT INTO live_questions (question, answer, outcome, chunk_ids, model, corpus_version) "
                "VALUES (%s, %s, %s, %s, %s, %s)",
                row,
            )
            purged = conn.execute(PURGE_SQL, (RETENTION_DAYS,)).rowcount
    except (ServiceUnavailable, psycopg.Error) as error:
        log.warning("live question not saved: %s", type(error).__name__)  # the message could quote the row
        return
    log.info("live question saved (%s), %d expired deleted", row[2], purged)


def ungraded(sample: int) -> list[dict]:
    """Up to `sample` random answers without grades, on the current corpus (older chunk ids may be gone)."""
    with _connect() as conn:
        return conn.execute(
            f"SELECT id, question, answer, chunk_ids FROM live_questions WHERE {KEPT_SQL} "
            "AND outcome = %s AND corpus_version = %s AND graded_at IS NULL ORDER BY random() LIMIT %s",
            (RETENTION_DAYS, OUTCOME_ANSWERED, corpus_version(), sample),
        ).fetchall()


def save_grades(row_id: int, grades: dict, judge_model: str) -> None:
    with _connect() as conn:
        conn.execute(
            "UPDATE live_questions SET faithfulness = %s, answer_relevancy = %s, problems = %s, judge_model = %s, "
            "graded_at = now() WHERE id = %s",
            (grades["faithfulness"], grades["answer_relevancy"], Jsonb(grades["problems"]), judge_model, row_id),
        )


def outcome_counts() -> dict[str, int]:
    with _connect() as conn:
        rows = conn.execute(
            f"SELECT outcome, count(*) AS n FROM live_questions WHERE {KEPT_SQL} GROUP BY outcome ORDER BY outcome",
            (RETENTION_DAYS,),
        ).fetchall()
    return {row["outcome"]: row["n"] for row in rows}


def worst(limit: int) -> list[dict]:
    """The graded answers with the lowest score on either metric."""
    with _connect() as conn:
        return conn.execute(
            "SELECT id, asked_at, question, answer, faithfulness, answer_relevancy, problems FROM live_questions "
            f"WHERE {KEPT_SQL} AND graded_at IS NOT NULL "
            "ORDER BY LEAST(faithfulness, answer_relevancy) NULLS LAST, id LIMIT %s",
            (RETENTION_DAYS, limit),
        ).fetchall()


def purge() -> int:
    with _connect() as conn:
        return conn.execute(PURGE_SQL, (RETENTION_DAYS,)).rowcount


def clear() -> int:
    with _connect() as conn:
        return conn.execute("DELETE FROM live_questions").rowcount


def print_worst(limit: int) -> None:
    rows = worst(limit)
    if not rows:
        print("no graded live answers; run quality/eval/run_deepeval.py --live")
    for row in rows:
        print(f"\n#{row['id']} {row['asked_at']:%Y-%m-%d}  faithfulness {row['faithfulness']}  "
              f"relevancy {row['answer_relevancy']}")  # fmt: skip
        print(f"Q: {row['question']}\nA: {row['answer']}")
        for problem in row["problems"]:
            print(f"- [{problem['metric']}, {problem['verdict']}] {problem['text']}: {problem['reason']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Live question log")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--worst", type=int, metavar="N", help="show the N lowest-graded live answers")
    action.add_argument("--purge", action="store_true", help=f"delete rows older than {RETENTION_DAYS} days")
    action.add_argument("--clear", action="store_true", help="delete every row")
    args = parser.parse_args()
    if args.worst is not None:
        print_worst(args.worst)
    else:
        print(f"live question rows deleted: {clear() if args.clear else purge()}")


if __name__ == "__main__":
    main()
