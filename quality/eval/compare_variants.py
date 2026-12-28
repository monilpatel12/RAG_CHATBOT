"""Compare candidate-count and per-URL-cap variants offline from saved reranker scores.

Valid because a cross-encoder score depends only on the (query, chunk) pair, not on
which other chunks were scored. No model calls; runs in seconds.
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))

from fetch_helpcentre_questions import canonicalize  # noqa: E402

BASELINE_PATH = EVAL_DIR / "results" / "archive" / "results_v1_baseline.json"
CANDIDATE_COUNTS = (20, 30, 50, 100)
URL_CAPS = (None, 1, 2)  # None = no cap
TOP_K = 6
REQUIRED_CONFIG = ("RERANK_MODEL", "RERANK_CANDIDATES", "MAX_CHUNKS_PER_URL", "USE_QUERY_INSTRUCTION")
COLUMNS = (
    ("tag", 18),
    ("model", 31),
    ("instr", 5),
    ("N", 4),
    ("cap", 4),
    ("R@6 in_corpus", 18),
    ("R@6 all", 7),
    ("cand@N in_corpus", 16),
    ("est. rerank ms*", 15),
)


def load_run(path: Path) -> dict:
    run = json.loads(path.read_text(encoding="utf-8"))
    missing = [key for key in REQUIRED_CONFIG if key not in run.get("config", {})]
    if missing:
        raise KeyError(f"{path.name}: config is missing {', '.join(missing)}; was it written by the new run_eval.py?")
    if not run.get("questions"):
        raise ValueError(f"{path.name} has no questions")
    for question in run["questions"]:
        if "scored_candidates" not in question:
            raise KeyError(f"{path.name}: question {question['id']} has no scored_candidates")
    return run


def run_tag(path: Path) -> str:
    stem = path.stem
    return stem[len("results_"):] if stem.startswith("results_") else stem


def top_urls(scored: list[dict], n: int, cap: int | None) -> tuple[list[str], list[dict]]:
    """First n by RRF rank -> rerank score desc (ties: RRF order, as in retrieve) -> cap -> top 6 urls."""
    pool = sorted(scored, key=lambda c: c["rrf_rank"])[:n]
    ranked = sorted(pool, key=lambda c: (-c["rerank_score"], c["rrf_rank"]))
    kept, per_url = [], {}
    for chunk in ranked:
        if cap is not None and per_url.get(chunk["url"], 0) >= cap:
            continue
        per_url[chunk["url"]] = per_url.get(chunk["url"], 0) + 1
        kept.append(chunk["url"])
        if len(kept) == TOP_K:
            break
    return kept, pool


def share(flags: list[bool]) -> float | None:
    return sum(flags) / len(flags) if flags else None


def fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def evaluate_variant(run: dict, n: int, cap: int | None) -> dict:
    hits, hits_in, cand_in = [], [], []
    for question in run["questions"]:
        gold = {canonicalize(url) for url in question["gold_urls"]}
        urls, pool = top_urls(question["scored_candidates"], n, cap)
        hit = any(canonicalize(url) in gold for url in urls)
        hits.append(hit)
        if question["in_corpus"]:
            hits_in.append(hit)
            cand_in.append(any(canonicalize(c["url"]) in gold for c in pool))
    return {"hits": hits, "hits_in": hits_in, "cand_in": cand_in}


def check_reproduces_run(path: Path, run: dict) -> None:
    """The variant matching the run's own settings must reproduce its stored hit_at_6 exactly."""
    config = run["config"]
    for question in run["questions"]:
        gold = {canonicalize(url) for url in question["gold_urls"]}
        urls, _ = top_urls(question["scored_candidates"], config["RERANK_CANDIDATES"], config["MAX_CHUNKS_PER_URL"])
        if any(canonicalize(url) in gold for url in urls) != question["hit_at_6"]:
            raise RuntimeError(f"{path.name}: offline replay does not match stored hit_at_6 for {question['id']}")


def print_row(values: tuple) -> None:
    print("  ".join(str(value).ljust(width) for value, (_, width) in zip(values, COLUMNS)))


def print_baseline() -> None:
    if not BASELINE_PATH.is_file():
        raise FileNotFoundError(f"{BASELINE_PATH} not found")
    metrics = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))["metrics"]
    recall_in = metrics["retrieval"]["recall_at_6_in_corpus"]
    candidate = metrics["diagnostic"]["candidate_recall"]
    print(
        f"baseline ({BASELINE_PATH.name}, as stored): Recall@6 in_corpus=true {fmt(recall_in['value'])} "
        f"(n={recall_in['n']}); candidate recall {fmt(candidate['value'])} (all questions, n={candidate['n']})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare reranker variants offline from saved scores")
    parser.add_argument("results", nargs="+", type=Path, help="quality/eval/results/results_<tag>.json files with scored_candidates")
    args = parser.parse_args()

    print_baseline()
    print()
    print_row(tuple(name for name, _ in COLUMNS))
    for path in args.results:
        run = load_run(path)
        check_reproduces_run(path, run)
        config = run["config"]
        median_rerank_ms = statistics.median(q["timings_ms"]["rerank"] for q in run["questions"])
        for n in (count for count in CANDIDATE_COUNTS if count <= config["RERANK_CANDIDATES"]):
            for cap in URL_CAPS:
                result = evaluate_variant(run, n, cap)
                print_row(
                    (
                        run_tag(path),
                        config["RERANK_MODEL"],
                        "on" if config["USE_QUERY_INSTRUCTION"] else "off",
                        n,
                        "none" if cap is None else cap,
                        f"{fmt(share(result['hits_in']))} (n={len(result['hits_in'])})",
                        fmt(share(result["hits"])),
                        fmt(share(result["cand_in"])),
                        f"{median_rerank_ms * n / config['RERANK_CANDIDATES']:.0f}",
                    )
                )
    print()
    print("* est. rerank ms is an estimate: the run's median rerank ms x N / its RERANK_CANDIDATES.")
    print("How to read it:")
    print("  - Query instruction effect: a run's row with N=100, cap=none vs the baseline line.")
    print("  - De-duplication effect: cap 1 or 2 vs cap none, same run and same N.")
    print("  - Candidate-count trade-off: rows with different N (Recall@6, candidate recall, est. rerank ms).")


if __name__ == "__main__":
    main()
