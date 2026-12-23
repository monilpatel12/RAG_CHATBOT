"""Hybrid retrieval: BM25 + dense -> RRF -> closed-program pages left out (optional) -> per-page cap
-> near-duplicate collapse (optional) -> cross-encoder rerank (optional) -> per-URL cap.
retrieve_many(): the same search for each of several queries, merged round-robin."""

# NEAR_DUPLICATE_JACCARD = 0.75 (Dec 14, top 20 fused candidates of 40 eval questions + the PGWP query, word diffs):
# every pair >= 0.75 was one template with only the subject swapped (college, program, form, country), like the
# "PGWP eligibility: <college>" notices (0.74-0.93); the highest pair with different content was 0.736 (CIT 0301 vs
# CIT 0533 document lists). The Collège Ellis notices (0.57-0.70 to the others) stay separate.

import collections
import logging
import re
import sys
import threading
import time
from contextlib import contextmanager

import httpx
from qdrant_client.http.exceptions import ResponseHandlingException

import rerank as reranker
from ingest import (
    DOCKER_HINT,
    Bm25Index,
    ServiceUnavailable,
    dense_search,
    embed_texts,
    fetch_chunks,
    fetch_page_titles,
    fetch_urls,
    load_config,
    onnx_device,
    postgres_bm25_rows,
    postgres_chunk_count,
    postgres_connect,
    qdrant_client,
    reciprocal_rank_fusion,
    tokenize,
    tokenize_stemmed,
)

# Defaults. configure() may override them before the first warm_up()/retrieve().
BM25_TOKENIZERS = {"raw": tokenize, "stemmed": tokenize_stemmed}
BM25_TOKENIZER = "stemmed"  # judged eval Dec 14 (Step E, n=98)
SEARCH_DEPTH = 200  # results taken from BM25, and from dense, before RRF; judged eval Dec 14 (Step E, n=98)
# At most this many chunks of each URL (best RRF first) before the cut to RERANK_CANDIDATES; None = no cap.
# Retrieval-only eval Dec 22 (Phase B2, n=115, draft labels): r_two_dedup (2 per page, 2 per URL, collapse)
# answer_found@6 51 vs 47 for r_base; 2 chunks alone or collapse alone did not pass the rule.
CANDIDATE_CHUNKS_PER_PAGE = 2  # Phase B2, see above
# What CANDIDATE_CHUNKS_PER_PAGE counts per: "page" (the URL, as measured in B2) or "section" (one parent section of
# a page: chunk_id "doc:parent:child" without the child). Dec 22: on a family-permit page with 14 matching chunks the
# right branch was its page's 6th, so the per-page cap cut it before the rerank; per section it was candidate 16 of
# 20. The final MAX_CHUNKS_PER_URL still applies per URL. Retrieval-only eval Dec 22 (corpus v4, n=115, draft labels):
# answer_found@6 58 per section (r4_v4) vs 60 per page (r4_cap_page), 0 gained / 2 lost (hc-1104, hc-1520), so by the
# rule fixed before the run (keep unless 2+ fewer) "page" stays the default.
CANDIDATE_CAP_SCOPES = ("page", "section")
CANDIDATE_CAP_SCOPE = "page"
# "keep": candidates as they are. "collapse": skip a candidate whose text is a near-duplicate of one kept.
NEAR_DUPLICATE_MODES = ("keep", "collapse")
NEAR_DUPLICATES = "collapse"  # Phase B2, see above
NEAR_DUPLICATE_JACCARD = 0.75  # chosen from data, see top of file
SHINGLE_WORDS = 3  # word n-gram size for the Jaccard similarity
TOKEN_RE = re.compile(r"[a-z0-9]+")
# Closed programs ("Closed: Agri-Food Pilot: ..."): their pages are left out of the candidates unless the question
# names the program, i.e. contains a distinctive word of the program name (the title part after "Closed:" up to the
# next colon): a word in at most CLOSED_NAME_MAX_TITLE_SHARE of all page titles, with at least CLOSED_NAME_MIN_CHARS
# characters, not a number. Generic words (apply, permanent, pilot, work) never count, so "Closed: How to apply"
# pages are always left out. Found Dec 22: a closed Agri-Food Pilot page ranked first for an Express Entry bridging
# open work permit question. Not measured by the eval yet (run_testset.py --closed-pages keep is the comparison).
CLOSED_PAGE_MODES = ("keep", "exclude_unless_named")
CLOSED_PAGES = "exclude_unless_named"
CLOSED_TITLE_RE = re.compile(r"^\s*closed\s*:\s*", re.IGNORECASE)
CLOSED_NAME_MAX_TITLE_SHARE = 0.01  # 33 of 3,365 titles on corpus v3: agri, hong, ukrainian, northern stay distinctive
CLOSED_NAME_MIN_CHARS = 3  # "pr" (as in "PR card") must not name the Hong Kong PR pathway
NO_RERANKER = "none"  # as rerank_model: keep the RRF order, rerank_score is None
# RRF-fused chunks sent to the reranker.
RERANK_CANDIDATES = 20  # eval Dec 8: R@6 0.466 vs 0.411 baseline; ~0.65 s rerank vs ~19 s
FINAL_TOP_K = 6
# At most this many chunks per URL in the final results.
MAX_CHUNKS_PER_URL = 2  # Phase B2 (r_two_dedup), see CANDIDATE_CHUNKS_PER_PAGE
# BGE v1.5 instruction for short query -> passage retrieval. Dense query only;
# BM25, the reranker and the stored chunks never get it. FastEmbed 0.9.1 does not add it.
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
USE_QUERY_INSTRUCTION = True  # eval Dec 8: R@6 0.466 vs 0.411 baseline; ~0.65 s rerank vs ~19 s
# Dense embedding choices. query_prefix goes on the query only (if use_query_instruction);
# documents were embedded without a prefix (ingest.py for bge-base, pipeline/embed_gpu.py for qwen3).
EMBEDDINGS = {
    "bge-base": {
        "model": "BAAI/bge-base-en-v1.5",
        "collection": "ircc_chunks",
        "query_prefix": QUERY_INSTRUCTION,
        "fix_command": r".venv-gpu\Scripts\python.exe ingest.py --ingest",
    },
    "qwen3": {
        "model": "Qwen/Qwen3-Embedding-0.6B",
        "collection": "ircc_chunks_qwen3",
        "query_prefix": (
            "Instruct: Given a question about Canadian immigration, retrieve passages from IRCC web pages "
            "that answer the question\nQuery:"
        ),
        "fix_command": r".venv-gpu\Scripts\python.exe pipeline\embed_gpu.py",
    },
}
EMBEDDING = "qwen3"  # judged eval Dec 14 (Step E, n=98): Answered@6 69 vs 65 for bge-base (same search + reranker)
WARM_UP_TEXT = "warm up"
# A stopped Qdrant: qdrant_client wraps the httpx error (ConnectError, a timeout) in ResponseHandlingException.
# ingest.qdrant_client() sets no timeout, so httpx's default (5 s for connect and for read) applies.
QDRANT_UNREACHABLE_MESSAGE = "cannot reach Qdrant at {host}:{port}: {cause}; " + DOCKER_HINT
CLI_ERROR_PREFIX = "error: "  # retrieve.py: a stopped Postgres or Qdrant prints one line, no stack trace
LOG_URL_SEGMENTS = 2  # "after-graduation/eligibility.html": the last segment alone is ambiguous in the log

log = logging.getLogger("retrieve")  # step timings only, never the question

last_timings: dict[str, float] = {}  # seconds per stage of the last retrieve() call
last_candidate_urls: list[str] = []  # urls of all fused candidates, RRF order, before rerank
last_scored_candidates: list[dict] = []  # every candidate, best first: url, chunk_id, rrf_rank, rerank_score
last_collapsed: int = 0  # candidates skipped as near-duplicates in the last retrieve() call
bm25_build_seconds: float | None = None  # time to build the BM25 index (once per process)

_settings = {
    "rerank_candidates": RERANK_CANDIDATES,
    "max_chunks_per_url": MAX_CHUNKS_PER_URL,
    "use_query_instruction": USE_QUERY_INSTRUCTION,
    "bm25_tokenizer": BM25_TOKENIZER,
    "search_depth": SEARCH_DEPTH,
    "candidate_chunks_per_page": CANDIDATE_CHUNKS_PER_PAGE,
    "candidate_cap_scope": CANDIDATE_CAP_SCOPE,
    "near_duplicates": NEAR_DUPLICATES,
    "closed_pages": CLOSED_PAGES,
    "use_reranker": True,
    "embedding": EMBEDDING,
}
_UNSET = object()  # configure(): candidate_chunks_per_page not given (None means "no cap")
_started = False  # set once warm_up()/retrieve() has run; configure() is refused after that
_config = None
_qdrant = None
_bm25_index = None
_bm25_lock = threading.Lock()
_closed_words = None  # url -> distinctive words of its closed program's name (CLOSED_PAGES); built once
_closed_lock = threading.Lock()


def configure(
    *,
    embedding: str | None = None,
    rerank_model: str | None = None,
    rerank_candidates: int | None = None,
    max_chunks_per_url: int | None = None,
    use_query_instruction: bool | None = None,
    bm25_tokenizer: str | None = None,
    search_depth: int | None = None,
    candidate_chunks_per_page=_UNSET,
    candidate_cap_scope: str | None = None,
    near_duplicates: str | None = None,
    closed_pages: str | None = None,
    one_chunk_per_page: bool | None = None,
) -> None:
    """Override defaults. Must be called before the first warm_up() or retrieve(). rerank_model may be "none".

    candidate_chunks_per_page: int >= 1, or None for no cap. one_chunk_per_page is its old alias
    (True -> 1, False -> None); passing both is an error.
    """
    if _started:
        raise RuntimeError("configure() must be called before the first warm_up() or retrieve()")
    if one_chunk_per_page is not None:
        if not isinstance(one_chunk_per_page, bool):
            raise ValueError(f"one_chunk_per_page must be a bool, got {one_chunk_per_page!r}")
        if candidate_chunks_per_page is not _UNSET:
            raise ValueError("pass candidate_chunks_per_page or one_chunk_per_page, not both")
        candidate_chunks_per_page = 1 if one_chunk_per_page else None
    if candidate_chunks_per_page is not _UNSET and candidate_chunks_per_page is not None and (
        type(candidate_chunks_per_page) is not int or candidate_chunks_per_page < 1
    ):
        raise ValueError(f"candidate_chunks_per_page must be an int >= 1 or None, got {candidate_chunks_per_page!r}")
    if near_duplicates is not None and near_duplicates not in NEAR_DUPLICATE_MODES:
        raise ValueError(f"near_duplicates must be one of {', '.join(NEAR_DUPLICATE_MODES)}, got {near_duplicates!r}")
    if candidate_cap_scope is not None and candidate_cap_scope not in CANDIDATE_CAP_SCOPES:
        raise ValueError(
            f"candidate_cap_scope must be one of {', '.join(CANDIDATE_CAP_SCOPES)}, got {candidate_cap_scope!r}"
        )
    if closed_pages is not None and closed_pages not in CLOSED_PAGE_MODES:
        raise ValueError(f"closed_pages must be one of {', '.join(CLOSED_PAGE_MODES)}, got {closed_pages!r}")
    if rerank_candidates is not None and (not isinstance(rerank_candidates, int) or rerank_candidates < FINAL_TOP_K):
        raise ValueError(f"rerank_candidates must be an int >= {FINAL_TOP_K}, got {rerank_candidates!r}")
    if max_chunks_per_url is not None and (type(max_chunks_per_url) is not int or max_chunks_per_url < 1):
        raise ValueError(f"max_chunks_per_url must be an int >= 1, got {max_chunks_per_url!r}")
    if use_query_instruction is not None and not isinstance(use_query_instruction, bool):
        raise ValueError(f"use_query_instruction must be a bool, got {use_query_instruction!r}")
    if bm25_tokenizer is not None and bm25_tokenizer not in BM25_TOKENIZERS:
        raise ValueError(f"bm25_tokenizer must be one of {', '.join(BM25_TOKENIZERS)}, got {bm25_tokenizer!r}")
    if search_depth is not None and (type(search_depth) is not int or search_depth < FINAL_TOP_K):
        raise ValueError(f"search_depth must be an int >= {FINAL_TOP_K}, got {search_depth!r}")
    if embedding is not None and embedding not in EMBEDDINGS:
        raise ValueError(f"embedding must be one of {', '.join(EMBEDDINGS)}, got {embedding!r}")
    if rerank_model is not None:
        if rerank_model != NO_RERANKER:
            reranker.set_model(rerank_model)
        _settings["use_reranker"] = rerank_model != NO_RERANKER
    if rerank_candidates is not None:
        _settings["rerank_candidates"] = rerank_candidates
    if max_chunks_per_url is not None:
        _settings["max_chunks_per_url"] = max_chunks_per_url
    if use_query_instruction is not None:
        _settings["use_query_instruction"] = use_query_instruction
    if bm25_tokenizer is not None:
        _settings["bm25_tokenizer"] = bm25_tokenizer
    if search_depth is not None:
        _settings["search_depth"] = search_depth
    if candidate_chunks_per_page is not _UNSET:
        _settings["candidate_chunks_per_page"] = candidate_chunks_per_page
    if near_duplicates is not None:
        _settings["near_duplicates"] = near_duplicates
    if candidate_cap_scope is not None:
        _settings["candidate_cap_scope"] = candidate_cap_scope
    if closed_pages is not None:
        _settings["closed_pages"] = closed_pages
    if embedding is not None:
        _settings["embedding"] = embedding


def current_settings() -> dict:
    """The values actually in use (after configure())."""
    embedding = _embedding()
    return {
        "EMBEDDING": _settings["embedding"],
        "EMBEDDING_MODEL": embedding["model"],
        "COLLECTION": embedding["collection"],
        "DEVICE": onnx_device(),
        "RERANK_MODEL": reranker.model_name() if _settings["use_reranker"] else NO_RERANKER,
        "RERANK_CANDIDATES": _settings["rerank_candidates"],
        "MAX_CHUNKS_PER_URL": _settings["max_chunks_per_url"],
        "USE_QUERY_INSTRUCTION": _settings["use_query_instruction"],
        "BM25_TOKENIZER": _settings["bm25_tokenizer"],
        "SEARCH_DEPTH": _settings["search_depth"],
        "CANDIDATE_CHUNKS_PER_PAGE": _settings["candidate_chunks_per_page"],
        "CANDIDATE_CAP_SCOPE": _settings["candidate_cap_scope"],
        "NEAR_DUPLICATES": _settings["near_duplicates"],
        "CLOSED_PAGES": _settings["closed_pages"],
        "FINAL_TOP_K": FINAL_TOP_K,
    }


def _embedding() -> dict:
    return EMBEDDINGS[_settings["embedding"]]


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


@contextmanager
def _qdrant_errors():
    """Raise a Qdrant connection failure (container stopped, timeout) as ServiceUnavailable with the Docker hint."""
    try:
        yield
    except ResponseHandlingException as error:
        if not isinstance(error.source, httpx.TransportError):
            raise
        config = _get_config()
        cause = f"{type(error.source).__name__}: {error.source}"
        raise ServiceUnavailable(
            QDRANT_UNREACHABLE_MESSAGE.format(host=config["QDRANT_HOST"], port=config["QDRANT_HTTP_PORT"], cause=cause)
        ) from error


def _get_bm25_index(conn) -> Bm25Index:
    global _bm25_index, bm25_build_seconds
    with _bm25_lock:
        if _bm25_index is None:
            started = time.perf_counter()
            rows = postgres_bm25_rows(conn)
            if not rows:
                raise ValueError("postgres has no chunks; run ingest.py --ingest first")
            _bm25_index = Bm25Index(rows, BM25_TOKENIZERS[_settings["bm25_tokenizer"]])
            bm25_build_seconds = time.perf_counter() - started
    return _bm25_index


def _rank_lookup(chunk_ids: list[str]) -> dict[str, int]:
    return {chunk_id: rank for rank, chunk_id in enumerate(chunk_ids, start=1)}


def _dense_query_text(query: str) -> str:
    return _embedding()["query_prefix"] + query if _settings["use_query_instruction"] else query


def _embed_query(text: str) -> list[float]:
    return embed_texts([text], model_name=_embedding()["model"])[0]


def _check_collection(conn) -> None:
    """The chosen collection must exist and hold one point per Postgres chunk."""
    embedding = _embedding()
    collection = embedding["collection"]
    client = _get_qdrant()
    fix = f"run: {embedding['fix_command']}"
    with _qdrant_errors():
        if not client.collection_exists(collection):
            raise RuntimeError(f"Qdrant collection {collection} does not exist; {fix}")
        points = client.count(collection, exact=True).count
    chunks = postgres_chunk_count(conn)
    if points != chunks:
        raise RuntimeError(f"Qdrant collection {collection} has {points} points but Postgres has {chunks} chunks; {fix}")


def _short_url(url: str) -> str:
    """The last LOG_URL_SEGMENTS path segments of a page URL, for the log."""
    return "/".join(url.rstrip("/").split("/")[-LOG_URL_SEGMENTS:])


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


def _closed_program_words(conn) -> dict[str, set[str]]:
    """url -> distinctive words of its closed program's name, for every closed page (see CLOSED_PAGES)."""
    global _closed_words
    with _closed_lock:
        if _closed_words is None:
            titles = fetch_page_titles(conn)
            title_counts = collections.Counter(word for title in titles.values() for word in set(_words(title)))
            most = CLOSED_NAME_MAX_TITLE_SHARE * len(titles)
            _closed_words = {}
            for url, title in titles.items():
                match = CLOSED_TITLE_RE.match(title)
                if match:
                    name = title[match.end() :].split(":", 1)[0]
                    _closed_words[url] = {
                        word for word in _words(name)
                        if len(word) >= CLOSED_NAME_MIN_CHARS and not word.isdigit() and title_counts[word] <= most
                    }  # fmt: skip
            log.info("closed-program pages: %d of %d", len(_closed_words), len(titles))
        return _closed_words


def _section_key(chunk_id: str) -> str:
    """The page section a chunk belongs to: its chunk_id "doc:parent:child" without the child."""
    section, separator, _child = chunk_id.rpartition(":")
    if not separator or not section:
        raise ValueError(f"chunk_id {chunk_id!r} is not doc:parent:child")
    return section


def _words(text: str) -> set[str]:
    return set(TOKEN_RE.findall(text.lower()))


def _ordered_candidate_ids(conn, query: str, bm25_ids: list[str], dense_ids: list[str]) -> tuple[list[str], int]:
    """All RRF-fused chunk_ids, best first, without closed-program pages the query does not name (CLOSED_PAGES),
    at most candidate_chunks_per_page per URL or per section (candidate_cap_scope). Not cut. Returns the ids and
    how many closed-page ids were left out."""
    fused_ids = reciprocal_rank_fusion([bm25_ids, dense_ids], len(bm25_ids) + len(dense_ids))
    cap = _settings["candidate_chunks_per_page"]
    leave_out_closed = _settings["closed_pages"] == "exclude_unless_named"
    if cap is None and not leave_out_closed:
        return fused_ids, 0
    urls = fetch_urls(conn, fused_ids)
    closed = _closed_program_words(conn) if leave_out_closed else {}
    query_words = _words(query)
    per_section = _settings["candidate_cap_scope"] == "section"
    kept: list[str] = []
    per_key: dict[str, int] = {}
    closed_skipped = 0
    for chunk_id in fused_ids:
        url = urls[chunk_id]
        if url in closed and not closed[url] & query_words:
            closed_skipped += 1
            continue
        key = _section_key(chunk_id) if per_section else url
        if cap is None or per_key.get(key, 0) < cap:
            per_key[key] = per_key.get(key, 0) + 1
            kept.append(chunk_id)
    return kept, closed_skipped


def shingles(text: str) -> set[tuple[str, ...]]:
    """Word SHINGLE_WORDS-grams of the lowercased [a-z0-9]+ tokens (empty if fewer tokens)."""
    tokens = TOKEN_RE.findall(text.lower())
    return {tuple(tokens[i : i + SHINGLE_WORDS]) for i in range(len(tokens) - SHINGLE_WORDS + 1)}


def text_similarity(text_a: str, shingles_a: set, text_b: str, shingles_b: set) -> float:
    """1.0 for identical text; else word-3-gram Jaccard. A text too short for shingles (e.g. mostly
    non-Latin script) only matches an identical text."""
    if text_a == text_b:
        return 1.0
    if not shingles_a or not shingles_b:
        return 0.0
    return len(shingles_a & shingles_b) / len(shingles_a | shingles_b)


def _collapse_near_duplicates(conn, ordered_ids: list[str], limit: int) -> tuple[list[dict], int]:
    """Walk best first, fetching `limit` chunks per batch; skip a chunk whose text is a near-duplicate
    (similarity >= NEAR_DUPLICATE_JACCARD) of one already kept. Stop at `limit` kept.
    Returns the kept chunks and how many were skipped."""
    kept: list[dict] = []
    kept_texts: list[tuple[str, set]] = []
    skipped = 0
    for start in range(0, len(ordered_ids), limit):
        for chunk in fetch_chunks(conn, ordered_ids[start : start + limit]):
            text = chunk["text"]
            chunk_shingles = shingles(text)
            if any(
                text_similarity(text, chunk_shingles, other_text, other_shingles) >= NEAR_DUPLICATE_JACCARD
                for other_text, other_shingles in kept_texts
            ):
                skipped += 1
                continue
            kept.append(chunk)
            kept_texts.append((text, chunk_shingles))
            if len(kept) == limit:
                return kept, skipped
    return kept, skipped


def _candidates(conn, query: str, bm25_ids: list[str], dense_ids: list[str]) -> tuple[list[dict], int, int]:
    """Up to rerank_candidates chunks, best RRF first, how many near-duplicates were skipped, and how many
    closed-program chunks were left out."""
    limit = _settings["rerank_candidates"]
    ordered_ids, closed_skipped = _ordered_candidate_ids(conn, query, bm25_ids, dense_ids)
    if _settings["near_duplicates"] == "keep":
        return fetch_chunks(conn, ordered_ids[:limit]), 0, closed_skipped
    chunks, collapsed = _collapse_near_duplicates(conn, ordered_ids, limit)
    return chunks, collapsed, closed_skipped


def _score(query: str, chunks: list[dict]) -> list[dict]:
    """Chunks with rerank_score, best first. Without a reranker: RRF order and rerank_score None."""
    if not _settings["use_reranker"]:
        return [{**chunk, "rerank_score": None} for chunk in chunks]
    return reranker.rerank(query, chunks, top_k=len(chunks)) if chunks else []


def warm_up() -> None:
    """Check the collection, then load the embedder, the reranker (if used) and the BM25 index."""
    global _started
    _started = True
    with postgres_connect(_get_config()) as conn:
        _check_collection(conn)
        _embed_query(WARM_UP_TEXT)
        _score(WARM_UP_TEXT, [{"text": WARM_UP_TEXT}])
        _get_bm25_index(conn)


def _search(query: str) -> tuple[list[dict], dict[str, float], int]:
    """One query: BM25 + dense -> RRF -> candidates -> rerank (log steps 1 to 4). Returns every candidate, best
    first, with bm25_rank, dense_rank, rrf_rank and rerank_score; the step timings (seconds); and how many
    near-duplicates were skipped. rrf_rank is the position among the candidates (after the closed-page rule, the
    per-page cap and any near-duplicate collapse)."""
    global last_candidate_urls, last_scored_candidates, _started
    if not query or not query.strip():
        raise ValueError("query is empty")
    _started = True
    timings: dict[str, float] = {}

    step = time.perf_counter()
    vector = _embed_query(_dense_query_text(query))
    timings["embed"] = time.perf_counter() - step
    log.info("1 EMBED   %s: %d numbers in %.0f ms", _embedding()["model"], len(vector), timings["embed"] * 1000)

    with postgres_connect(_get_config()) as conn:
        step = time.perf_counter()
        bm25_ids = _get_bm25_index(conn).search(query, _settings["search_depth"])
        timings["bm25"] = time.perf_counter() - step
        log.info("2 BM25    %d chunks in %.0f ms", len(bm25_ids), timings["bm25"] * 1000)

        step = time.perf_counter()
        with _qdrant_errors():
            dense_ids = dense_search(_get_qdrant(), vector, _settings["search_depth"], _embedding()["collection"])
        timings["dense"] = time.perf_counter() - step
        log.info(
            "3 QDRANT  %d chunks from %s in %.0f ms",
            len(dense_ids), _embedding()["collection"], timings["dense"] * 1000,
        )  # fmt: skip

        step = time.perf_counter()
        chunks, collapsed, closed_skipped = _candidates(conn, query, bm25_ids, dense_ids)  # "fetch" includes the collapse
        timings["fetch"] = time.perf_counter() - step

    bm25_ranks = _rank_lookup(bm25_ids)
    dense_ranks = _rank_lookup(dense_ids)
    for rrf_rank, chunk in enumerate(chunks, start=1):
        chunk["bm25_rank"] = bm25_ranks.get(chunk["chunk_id"])
        chunk["dense_rank"] = dense_ranks.get(chunk["chunk_id"])
        chunk["rrf_rank"] = rrf_rank
    last_candidate_urls = [chunk["url"] for chunk in chunks]

    step = time.perf_counter()
    scored = _score(query, chunks)
    timings["rerank"] = time.perf_counter() - step
    log.info(
        "4 RERANK  %d fused candidates (skipped: %d near-duplicates, %d closed-program chunks) in %.0f ms",
        len(scored), collapsed, closed_skipped, timings["rerank"] * 1000,
    )  # fmt: skip
    last_scored_candidates = [
        {
            "url": chunk["url"],
            "chunk_id": chunk["chunk_id"],
            "rrf_rank": chunk["rrf_rank"],
            "rerank_score": chunk["rerank_score"],
        }
        for chunk in scored
    ]
    return scored, timings, collapsed


def _log_results(results: list[dict]) -> None:
    log.info("5 TO LLM  best %d chunks:", len(results))
    for n, chunk in enumerate(results, start=1):
        score = "none" if chunk["rerank_score"] is None else f"{chunk['rerank_score']:.2f}"
        log.info(
            "  [%d] rerank=%s bm25 rank=%s qdrant rank=%s | %s | %s",
            n, score, chunk["bm25_rank"], chunk["dense_rank"], chunk["section"], _short_url(chunk["url"]),
        )  # fmt: skip


def retrieve(query: str, top_k: int = FINAL_TOP_K) -> list[dict]:
    """Return up to top_k chunks (per-URL capped) with bm25_rank, dense_rank, rrf_rank, rerank_score."""
    global last_timings, last_collapsed
    started = time.perf_counter()
    scored, timings, collapsed = _search(query)
    results = _cap_per_url(scored, _settings["max_chunks_per_url"], top_k)
    _log_results(results)
    timings["total"] = time.perf_counter() - started
    last_timings = timings
    last_collapsed = collapsed
    return results


def _merge_round_robin(ranked: list[list[dict]], max_per_url: int, top_k: int) -> list[dict]:
    """Take each list's best chunk not taken yet in turn (list 1, list 2, ..., then again), keeping at most
    max_per_url per URL, until top_k or every list is used up."""
    taken: list[dict] = []
    taken_ids: set[str] = set()
    per_url: collections.Counter = collections.Counter()
    positions = [0] * len(ranked)
    while len(taken) < top_k:
        took_any = False
        for index, chunks in enumerate(ranked):
            while positions[index] < len(chunks) and len(taken) < top_k:
                chunk = chunks[positions[index]]
                positions[index] += 1
                if chunk["chunk_id"] in taken_ids or per_url[chunk["url"]] >= max_per_url:
                    continue
                taken.append(chunk)
                taken_ids.add(chunk["chunk_id"])
                per_url[chunk["url"]] += 1
                took_any = True
                break
        if not took_any:
            break
    return taken


def retrieve_many(queries: list[str], top_k: int = FINAL_TOP_K) -> list[dict]:
    """The parts of one question: each query is searched as in retrieve(), then the ranked lists are merged
    round-robin, so every part gets chunks (see _merge_round_robin). One query: the same as retrieve().
    last_timings adds up the steps of all searches; last_scored_candidates and last_candidate_urls join them."""
    global last_timings, last_collapsed, last_candidate_urls, last_scored_candidates
    if not queries:
        raise ValueError("no queries")
    if len(queries) == 1:
        return retrieve(queries[0], top_k)
    started = time.perf_counter()
    ranked: list[list[dict]] = []
    timings: collections.Counter = collections.Counter()
    collapsed = 0
    candidate_urls: list[str] = []
    scored_candidates: list[dict] = []
    for number, query in enumerate(queries, start=1):
        log.info("search %d of %d", number, len(queries))
        scored, search_timings, skipped = _search(query)
        ranked.append(scored)
        timings.update(search_timings)
        collapsed += skipped
        candidate_urls += last_candidate_urls
        scored_candidates += last_scored_candidates
    results = _merge_round_robin(ranked, _settings["max_chunks_per_url"], top_k)
    _log_results(results)
    last_timings = {**timings, "total": time.perf_counter() - started}
    last_collapsed = collapsed
    last_candidate_urls = candidate_urls
    last_scored_candidates = scored_candidates
    return results


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("ingest").setLevel(logging.INFO)  # shows the device each model runs on
    if len(sys.argv) != 2 or not sys.argv[1].strip():
        raise SystemExit(r'usage: .venv-gpu\Scripts\python.exe retrieve.py "question text"')
    query = sys.argv[1]

    started = time.perf_counter()
    try:
        warm_up()
    except ServiceUnavailable as error:
        raise SystemExit(CLI_ERROR_PREFIX + str(error)) from None
    print(f"warm-up (collection check + embedder + BM25 + reranker if used): {(time.perf_counter() - started) * 1000:.0f} ms")
    print(f"BM25 index build: {bm25_build_seconds * 1000:.0f} ms")
    print(f"settings: {current_settings()}")

    try:
        results = retrieve(query)
    except ServiceUnavailable as error:
        raise SystemExit(CLI_ERROR_PREFIX + str(error)) from None
    print(f"query: {query}")
    print(f"candidates: {len(last_scored_candidates)}, near-duplicates skipped: {last_collapsed}")
    for rank, chunk in enumerate(results, start=1):
        score = "none" if chunk["rerank_score"] is None else f"{chunk['rerank_score']:.3f}"
        print(
            f"{rank}. score={score} bm25={chunk['bm25_rank']} "
            f"dense={chunk['dense_rank']} rrf={chunk['rrf_rank']}\n"
            f"   {chunk['url']}\n"
            f"   section: {chunk['section']}"
        )
    urls = [chunk["url"] for chunk in results]
    print(f"distinct urls in results: {len(set(urls))} / {len(urls)}")
    print("timings (ms): " + ", ".join(f"{name}={secs * 1000:.0f}" for name, secs in last_timings.items()))


if __name__ == "__main__":
    main()
