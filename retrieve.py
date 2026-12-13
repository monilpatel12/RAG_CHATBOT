"""Hybrid retrieval: BM25 + dense -> RRF -> cross-encoder rerank -> per-URL cap."""

import sys
import threading
import time

import rerank as reranker
from ingest import (
    BM25_TOP_K,
    DENSE_TOP_K,
    Bm25Index,
    dense_search,
    embed_texts,
    fetch_chunks,
    load_config,
    postgres_bm25_rows,
    postgres_connect,
    qdrant_client,
    reciprocal_rank_fusion,
)

# Defaults. configure() may override them before the first warm_up()/retrieve().
# RRF-fused chunks sent to the reranker.
RERANK_CANDIDATES = 20  # eval Dec 8: R@6 0.466 vs 0.411 baseline; ~0.65 s rerank vs ~19 s
FINAL_TOP_K = 6
# At most this many chunks per URL in the final results.
MAX_CHUNKS_PER_URL = 1  # eval Dec 8: R@6 0.466 vs 0.411 baseline; ~0.65 s rerank vs ~19 s
# BGE v1.5 instruction for short query -> passage retrieval. Dense query only;
# BM25, the reranker and the stored chunks never get it. FastEmbed 0.9.1 does not add it.
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
USE_QUERY_INSTRUCTION = True  # eval Dec 8: R@6 0.466 vs 0.411 baseline; ~0.65 s rerank vs ~19 s
WARM_UP_TEXT = "warm up"

last_timings: dict[str, float] = {}  # seconds per stage of the last retrieve() call
last_candidate_urls: list[str] = []  # urls of all fused candidates, RRF order, before rerank
last_scored_candidates: list[dict] = []  # every reranked candidate: url, chunk_id, rrf_rank, rerank_score
bm25_build_seconds: float | None = None  # time to build the BM25 index (once per process)

_settings = {
    "rerank_candidates": RERANK_CANDIDATES,
    "max_chunks_per_url": MAX_CHUNKS_PER_URL,
    "use_query_instruction": USE_QUERY_INSTRUCTION,
}
_started = False  # set once warm_up()/retrieve() has run; configure() is refused after that
_config = None
_qdrant = None
_bm25_index = None
_bm25_lock = threading.Lock()


def configure(
    *,
    rerank_model: str | None = None,
    rerank_candidates: int | None = None,
    max_chunks_per_url: int | None = None,
    use_query_instruction: bool | None = None,
) -> None:
    """Override defaults. Must be called before the first warm_up() or retrieve()."""
    if _started:
        raise RuntimeError("configure() must be called before the first warm_up() or retrieve()")
    if rerank_candidates is not None and (not isinstance(rerank_candidates, int) or rerank_candidates < FINAL_TOP_K):
        raise ValueError(f"rerank_candidates must be an int >= {FINAL_TOP_K}, got {rerank_candidates!r}")
    if max_chunks_per_url is not None and (not isinstance(max_chunks_per_url, int) or max_chunks_per_url < 1):
        raise ValueError(f"max_chunks_per_url must be an int >= 1, got {max_chunks_per_url!r}")
    if use_query_instruction is not None and not isinstance(use_query_instruction, bool):
        raise ValueError(f"use_query_instruction must be a bool, got {use_query_instruction!r}")
    if rerank_model is not None:
        reranker.set_model(rerank_model)
    if rerank_candidates is not None:
        _settings["rerank_candidates"] = rerank_candidates
    if max_chunks_per_url is not None:
        _settings["max_chunks_per_url"] = max_chunks_per_url
    if use_query_instruction is not None:
        _settings["use_query_instruction"] = use_query_instruction


def current_settings() -> dict:
    """The values actually in use (after configure())."""
    return {
        "RERANK_MODEL": reranker.model_name(),
        "RERANK_CANDIDATES": _settings["rerank_candidates"],
        "MAX_CHUNKS_PER_URL": _settings["max_chunks_per_url"],
        "USE_QUERY_INSTRUCTION": _settings["use_query_instruction"],
        "FINAL_TOP_K": FINAL_TOP_K,
    }


def _get_config() -> dict:
    global _config
    if _config is None:
        _config = load_config()
    return _config


def _get_qdrant():
    global _qdrant
    if _qdrant is None:
        _qdrant = qdrant_client(_get_config())
    return _qdrant


def _get_bm25_index(conn) -> Bm25Index:
    global _bm25_index, bm25_build_seconds
    with _bm25_lock:
        if _bm25_index is None:
            started = time.perf_counter()
            rows = postgres_bm25_rows(conn)
            if not rows:
                raise ValueError("postgres has no chunks; run ingest.py --ingest first")
            _bm25_index = Bm25Index(rows)
            bm25_build_seconds = time.perf_counter() - started
    return _bm25_index


def _rank_lookup(chunk_ids: list[str]) -> dict[str, int]:
    return {chunk_id: rank for rank, chunk_id in enumerate(chunk_ids, start=1)}


def _dense_query_text(query: str) -> str:
    return QUERY_INSTRUCTION + query if _settings["use_query_instruction"] else query


def _cap_per_url(scored: list[dict], max_per_url: int, top_k: int) -> list[dict]:
    """Walk best-first; keep a chunk only while its URL has fewer than max_per_url kept."""
    kept: list[dict] = []
    per_url: dict[str, int] = {}
    for chunk in scored:
        if per_url.get(chunk["url"], 0) >= max_per_url:
            continue
        per_url[chunk["url"]] = per_url.get(chunk["url"], 0) + 1
        kept.append(chunk)
        if len(kept) == top_k:
            break
    return kept


def warm_up() -> None:
    """Load the embedder, the reranker and the BM25 index."""
    global _started
    _started = True
    embed_texts([WARM_UP_TEXT])
    reranker.rerank(WARM_UP_TEXT, [{"text": WARM_UP_TEXT}], 1)
    with postgres_connect(_get_config()) as conn:
        _get_bm25_index(conn)


def retrieve(query: str, top_k: int = FINAL_TOP_K) -> list[dict]:
    """Return up to top_k reranked chunks (per-URL capped) with bm25_rank, dense_rank, rrf_rank, rerank_score."""
    global last_timings, last_candidate_urls, last_scored_candidates, _started
    if not query or not query.strip():
        raise ValueError("query is empty")
    _started = True
    timings: dict[str, float] = {}
    started = time.perf_counter()

    step = time.perf_counter()
    vector = embed_texts([_dense_query_text(query)])[0]
    timings["embed"] = time.perf_counter() - step

    with postgres_connect(_get_config()) as conn:
        step = time.perf_counter()
        bm25_ids = _get_bm25_index(conn).search(query, BM25_TOP_K)
        timings["bm25"] = time.perf_counter() - step

        step = time.perf_counter()
        dense_ids = dense_search(_get_qdrant(), vector, DENSE_TOP_K)
        timings["dense"] = time.perf_counter() - step

        fused_ids = reciprocal_rank_fusion([bm25_ids, dense_ids], _settings["rerank_candidates"])

        step = time.perf_counter()
        chunks = fetch_chunks(conn, fused_ids)
        timings["fetch"] = time.perf_counter() - step

    bm25_ranks = _rank_lookup(bm25_ids)
    dense_ranks = _rank_lookup(dense_ids)
    for rrf_rank, chunk in enumerate(chunks, start=1):
        chunk["bm25_rank"] = bm25_ranks.get(chunk["chunk_id"])
        chunk["dense_rank"] = dense_ranks.get(chunk["chunk_id"])
        chunk["rrf_rank"] = rrf_rank
    last_candidate_urls = [chunk["url"] for chunk in chunks]

    step = time.perf_counter()
    scored = reranker.rerank(query, chunks, top_k=len(chunks)) if chunks else []
    timings["rerank"] = time.perf_counter() - step
    last_scored_candidates = [
        {
            "url": chunk["url"],
            "chunk_id": chunk["chunk_id"],
            "rrf_rank": chunk["rrf_rank"],
            "rerank_score": chunk["rerank_score"],
        }
        for chunk in scored
    ]
    results = _cap_per_url(scored, _settings["max_chunks_per_url"], top_k)

    timings["total"] = time.perf_counter() - started
    last_timings = timings
    return results


def main() -> None:
    if len(sys.argv) != 2 or not sys.argv[1].strip():
        raise SystemExit('usage: py -3.11 retrieve.py "question text"')
    query = sys.argv[1]

    started = time.perf_counter()
    warm_up()
    print(f"warm-up (embedder + reranker + BM25): {(time.perf_counter() - started) * 1000:.0f} ms")
    print(f"BM25 index build: {bm25_build_seconds * 1000:.0f} ms")
    print(f"settings: {current_settings()}")

    results = retrieve(query)
    print(f"query: {query}")
    print(f"candidates reranked: {len(last_scored_candidates)}")
    for rank, chunk in enumerate(results, start=1):
        print(
            f"{rank}. score={chunk['rerank_score']:.3f} bm25={chunk['bm25_rank']} "
            f"dense={chunk['dense_rank']} rrf={chunk['rrf_rank']}\n"
            f"   {chunk['url']}\n"
            f"   section: {chunk['section']}"
        )
    urls = [chunk["url"] for chunk in results]
    print(f"distinct urls in results: {len(set(urls))} / {len(urls)}")
    print("timings (ms): " + ", ".join(f"{name}={secs * 1000:.0f}" for name, secs in last_timings.items()))


if __name__ == "__main__":
    main()
