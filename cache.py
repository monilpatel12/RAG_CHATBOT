"""Query cache in Postgres: exact normalized match; cosine similarity over stored embeddings only if SEMANTIC_MATCHING."""

import argparse
import logging
import math
import os
import re

from psycopg.types.json import Jsonb

from quality.guardrails import REDACTED
from ingest import embed_texts, load_config, postgres_connect

# bge similarity cannot separate paraphrases from different questions (PROJECT_CONTEXT, Dec 8):
# 'extend my work permit' scored 0.8567 vs the real paraphrase 0.8575; keep off until a same-question check exists
SEMANTIC_MATCHING = False
# While off, the bge-base embedder is never loaded: rows are stored with this empty embedding, and semantic
# lookups (if turned on later) skip such rows.
NO_EMBEDDING: list[float] = []
HIT_THRESHOLD = 0.92  # above: return the cached answer
REUSE_CHUNKS_THRESHOLD = 0.85  # 0.85-0.92: reuse the cached chunks, regenerate the answer
TTL_DAYS = 30
CORPUS_VERSION_ENV = "CORPUS_VERSION"
DEFAULT_CORPUS_VERSION = "v4"  # v4: nested heading path in each chunk's heading line, <summary> boxes as sub-headings (Dec 22); v3: sitemap refresh, untitled PDFs parsed, HelpCentre answers (Dec 22, Phase D); v2: news + passports excluded (Dec 8)
SIMILARITY_DECIMALS = 4
PUNCTUATION_RE = re.compile(r"[^\w\s]")
WHITESPACE_RE = re.compile(r"\s+")

log = logging.getLogger("cache")

_table_ready = False


def corpus_version() -> str:
    return os.environ.get(CORPUS_VERSION_ENV, "").strip() or DEFAULT_CORPUS_VERSION


def normalize(query: str) -> str:
    return WHITESPACE_RE.sub(" ", PUNCTUATION_RE.sub("", query.lower())).strip()


def _connect():
    global _table_ready
    conn = postgres_connect(load_config())
    if not _table_ready:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS query_cache (
                    id BIGSERIAL PRIMARY KEY,
                    normalized_query TEXT NOT NULL,
                    query_embedding JSONB NOT NULL,
                    answer TEXT NOT NULL,
                    citations JSONB NOT NULL,
                    chunks_used JSONB NOT NULL,
                    provider TEXT,
                    model TEXT,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                    corpus_version TEXT NOT NULL
                )
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS query_cache_version_query_idx "
                "ON query_cache (corpus_version, normalized_query)"
            )
        conn.commit()
        _table_ready = True
    return conn


def _embed(query: str) -> list[float]:
    if not SEMANTIC_MATCHING:
        raise RuntimeError("cache embedding requested while SEMANTIC_MATCHING is off")
    return embed_texts([query.strip()])[0]


def _cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"embedding sizes differ: {len(a)} vs {len(b)}")
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def _answer_hit(row: dict, similarity: float) -> dict:
    return {
        "kind": "answer",
        "similarity": round(similarity, SIMILARITY_DECIMALS),
        "answer": row["answer"],
        "citations": row["citations"],
        "chunks_used": row["chunks_used"],
        "provider": row["provider"],
        "model": row["model"],
    }


VALID_ROWS_SQL = """
    FROM query_cache
    WHERE corpus_version = %s AND created_at > now() - make_interval(days => %s)
"""


def get_cached_answer(query: str) -> dict | None:
    """Exact normalized match, else the most similar cached query (see thresholds), else None."""
    if not query or not query.strip():
        raise ValueError("query is empty")
    version = corpus_version()
    with _connect() as conn:
        exact = conn.execute(
            "SELECT answer, citations, chunks_used, provider, model"
            + VALID_ROWS_SQL
            + "AND normalized_query = %s ORDER BY created_at DESC LIMIT 1",
            (version, TTL_DAYS, normalize(query)),
        ).fetchone()
        if exact:
            log.info("cache lookup: exact match")
            return _answer_hit(exact, 1.0)
        if not SEMANTIC_MATCHING:
            log.info("cache lookup: no exact match (semantic matching off)")
            return None
        rows = conn.execute(
            "SELECT query_embedding, answer, citations, chunks_used, provider, model"
            + VALID_ROWS_SQL
            + "AND jsonb_array_length(query_embedding) > 0",  # rows stored while semantic matching was off
            (version, TTL_DAYS),
        ).fetchall()
    if not rows:
        log.info("cache lookup: no valid rows")
        return None

    vector = _embed(query)
    best, best_similarity = None, -1.0
    for row in rows:
        similarity = _cosine(vector, row["query_embedding"])
        if similarity > best_similarity:
            best, best_similarity = row, similarity
    log.info("cache lookup: best similarity %.4f over %d rows", best_similarity, len(rows))
    if best_similarity > HIT_THRESHOLD:
        return _answer_hit(best, best_similarity)
    if best_similarity >= REUSE_CHUNKS_THRESHOLD:
        return {
            "kind": "chunks",
            "similarity": round(best_similarity, SIMILARITY_DECIMALS),
            "chunks_used": best["chunks_used"],
        }
    return None


def store_answer(query: str, answer: dict) -> None:
    """Store a generated answer, unless a guardrail blocked or replaced it, or it has invalid citations or
    invented URLs. query must be the redacted standalone question (generate.py), so personal details never
    reach Postgres."""
    if not query or not query.strip():
        raise ValueError("query is empty")
    guardrail = answer["guardrail"]
    if guardrail is not None and guardrail["action"] != REDACTED:  # only redacted answers are cached
        log.info("not caching: guardrail %s %s", guardrail["name"], guardrail["action"])
        return
    if answer["invalid_citations"] or answer["invented_urls"]:
        log.warning(
            "not caching: %d invalid citations, %d invented urls",
            len(answer["invalid_citations"]),
            len(answer["invented_urls"]),
        )
        return
    with _connect() as conn:
        # Expired rows are never served; delete them too, so no question is kept longer than the app says.
        conn.execute("DELETE FROM query_cache WHERE created_at <= now() - make_interval(days => %s)", (TTL_DAYS,))
        conn.execute(
            """
            INSERT INTO query_cache (normalized_query, query_embedding, answer, citations,
                                     chunks_used, provider, model, corpus_version)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                normalize(query),
                Jsonb(_embed(query) if SEMANTIC_MATCHING else NO_EMBEDDING),
                answer["answer"],
                Jsonb(answer["citations"]),
                Jsonb(answer["chunks_used"]),
                answer["provider"],
                answer["model"],
                corpus_version(),
            ),
        )
    log.info("cache stored (corpus_version=%s)", corpus_version())


def clear_cache() -> int:
    with _connect() as conn:
        deleted = conn.execute("DELETE FROM query_cache").rowcount
    return deleted


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic query cache")
    parser.add_argument("--clear", action="store_true", help="delete all cached rows")
    args = parser.parse_args()
    if not args.clear:
        parser.error("nothing to do; use --clear")
    print(f"cache rows deleted: {clear_cache()}")


if __name__ == "__main__":
    main()
