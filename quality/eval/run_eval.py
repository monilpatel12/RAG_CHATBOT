"""Measure retrieval (Recall@6) and, with --with-generation, answers (citation hit rate) on quality/eval/data/questions.json."""

import argparse
import json
import math
import os
import re
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
ROOT = EVAL_DIR.parents[1]  # project root (quality/eval/ is in quality/)
sys.path.insert(0, str(ROOT))

import retrieve as retrieval  # noqa: E402  (module import: last_* lists are reassigned per call)
from fetch_helpcentre_questions import canonicalize  # noqa: E402

RESULTS_DIR = EVAL_DIR / "results"
QUESTIONS_PATH = EVAL_DIR / "data" / "questions.json"
PARTIAL_PATH = RESULTS_DIR / "results.partial.jsonl"
RESULTS_PATH = RESULTS_DIR / "results.json"
PROTECTED_TAGS = ("v1_baseline",)  # never overwrite quality/eval/results/archive/results_v1_baseline.json
TAG_PATTERN = re.compile(r"[A-Za-z0-9_-]+")
RUN_CONFIG_KEY = "run_config"  # stored on each partial line for resume safety
REQUIRED_KEYS = ("id", "question", "gold_urls", "in_corpus")
DEFAULT_CORPUS_VERSION = "v2"  # v2: news + passports excluded, last_modified added (Dec 8)
WORST_COUNT = 10
WORST_TOP_URLS = 3
LATENCY_PERCENTILE = 95
MS_PER_SECOND = 1000
LLM_CHAIN_ENV = "LLM_CHAIN"  # read by llm.py; set before generate/llm are imported
# NVIDIA only by default: Gemini's 20/day free quota would run out partway, and one run must not mix models.
# minimax removed Dec 21 (timed out on every ping).
DEFAULT_EVAL_CHAIN = "nvidia:nvidia/nemotron-3.5-super-vl-120b-a12b"
NO_CANDIDATE_CAP = "none"  # --candidate-chunks-per-page none: no per-URL cap before the rerank cut
MODE_RETRIEVAL = "retrieval"
MODE_GENERATION = "retrieval+generation"


def load_questions(path: Path) -> list[dict]:
    questions = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(questions, list) or not questions:
        raise ValueError(f"{path} is empty; run quality/eval/fetch_helpcentre_questions.py first")
    seen = set()
    for index, record in enumerate(questions):
        missing = [key for key in REQUIRED_KEYS if key not in record]
        if missing:
            raise KeyError(f"question {index} is missing {', '.join(missing)}")
        if not str(record["question"]).strip():
            raise ValueError(f"question {record['id']} has empty question text")
        if not record["gold_urls"]:
            raise ValueError(f"question {record['id']} has no gold_urls")
        if record["id"] in seen:
            raise ValueError(f"duplicate question id {record['id']}")
        seen.add(record["id"])
    return questions


def output_paths(tag: str | None) -> tuple[Path, Path]:
    if tag is None:
        return PARTIAL_PATH, RESULTS_PATH
    if not TAG_PATTERN.fullmatch(tag):
        raise ValueError(f"--tag may contain only letters, digits, _ and -, got {tag!r}")
    if tag in PROTECTED_TAGS:
        raise ValueError(f"--tag {tag} would overwrite a protected results file")
    return RESULTS_DIR / f"results_{tag}.partial.jsonl", RESULTS_DIR / f"results_{tag}.json"


def run_config(llm_chain: str | None) -> dict:
    """Settings actually in use (EMBEDDING_MODEL, COLLECTION, DEVICE included); stored in results and partials."""
    settings = retrieval.current_settings()
    return {
        **settings,
        "BM25_TOP_K": settings["SEARCH_DEPTH"],
        "DENSE_TOP_K": settings["SEARCH_DEPTH"],
        "MODE": MODE_GENERATION if llm_chain else MODE_RETRIEVAL,
        "LLM_CHAIN": llm_chain,
    }


def load_partial(path: Path, questions_by_id: dict[str, dict], config: dict) -> dict[str, dict]:
    done = {}
    if not path.is_file():
        return done
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        if record.pop(RUN_CONFIG_KEY, None) != config:
            raise ValueError(
                f"{path.name} line {line_number}: saved run config differs from the current flags; rerun with --fresh"
            )
        source = questions_by_id.get(record["id"])
        if source and (source["question"] != record["question"] or source["gold_urls"] != record["gold_urls"]):
            raise ValueError(
                f"{path.name} line {line_number}: {record['id']} differs from questions.json; rerun with --fresh"
            )
        done[record["id"]] = record
    return done


def generation_fields(question: dict, chunks: list[dict], gold: set[str], answer_fn) -> dict:
    """Answer from the chunks retrieve() already returned; no cache. An all-models failure is recorded, not raised."""
    try:
        result = answer_fn(question["question"], chunks=chunks, use_cache=False)
    except RuntimeError as error:
        return {
            "answer": None,
            "refused": False,
            "cited_urls": [],
            "invalid_citations": [],
            "invented_urls": [],
            "citation_hit": False,
            "provider": None,
            "model": None,
            "attempts": [],
            "input_tokens": 0,
            "output_tokens": 0,
            "llm_ms": None,
            "error": str(error),
        }
    cited_urls = [citation["url"] for citation in result["citations"]]
    return {
        "answer": result["answer"],
        "refused": result["refused"],
        "cited_urls": cited_urls,
        "invalid_citations": result["invalid_citations"],
        "invented_urls": result["invented_urls"],
        "citation_hit": any(canonicalize(url) in gold for url in cited_urls),
        "provider": result["provider"],
        "model": result["model"],
        "attempts": result["attempts"],
        "input_tokens": result["input_tokens"],
        "output_tokens": result["output_tokens"],
        "llm_ms": result["timings_ms"]["llm"],
        "error": None,
    }


def evaluate_question(question: dict, answer_fn=None) -> dict:
    gold = {canonicalize(url) for url in question["gold_urls"]}
    results = retrieval.retrieve(question["question"])
    retrieved_urls = [canonicalize(row["url"]) for row in results]
    first_hit_rank = next((rank for rank, url in enumerate(retrieved_urls, start=1) if url in gold), None)
    record = {
        "id": question["id"],
        "question": question["question"],
        "in_corpus": question["in_corpus"],
        "gold_urls": question["gold_urls"],
        "retrieved": [
            {
                "chunk_id": row["chunk_id"],
                "url": row["url"],
                "section": row["section"],
                "rerank_score": row["rerank_score"],
                "bm25_rank": row["bm25_rank"],
                "dense_rank": row["dense_rank"],
            }
            for row in results
        ],
        "hit_at_6": first_hit_rank is not None,
        "first_hit_rank": first_hit_rank,
        "candidate_hit": any(canonicalize(url) in gold for url in retrieval.last_candidate_urls),
        "collapsed": retrieval.last_collapsed,  # candidates skipped as near-duplicates
        "timings_ms": {name: secs * MS_PER_SECOND for name, secs in retrieval.last_timings.items()},
        "scored_candidates": retrieval.last_scored_candidates,
    }
    if answer_fn is not None:
        record.update(generation_fields(question, results, gold, answer_fn))
    return record


def recall(records: list[dict], key: str) -> dict:
    n = len(records)
    return {"n": n, "value": (sum(record[key] for record in records) / n) if n else None}


def percentile(values: list[float], pct: int) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(pct / 100 * len(ordered)) - 1)]


def by_corpus(records: list[dict], key: str, prefix: str) -> dict:
    return {
        f"{prefix}_all": recall(records, key),
        f"{prefix}_in_corpus": recall([r for r in records if r["in_corpus"]], key),
        f"{prefix}_not_in_corpus": recall([r for r in records if not r["in_corpus"]], key),
    }


def spread(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "median": None, f"p{LATENCY_PERCENTILE}": None}
    return {
        "n": len(values),
        "median": statistics.median(values),
        f"p{LATENCY_PERCENTILE}": percentile(values, LATENCY_PERCENTILE),
    }


def generation_metrics(records: list[dict]) -> dict:
    answered = [r for r in records if r["error"] is None]
    models: dict[str, int] = {}
    for record in answered:
        models[f"{record['provider']}:{record['model']}"] = models.get(f"{record['provider']}:{record['model']}", 0) + 1
    return {
        "headline": by_corpus(records, "citation_hit", "citation_hit_rate"),  # errors count as misses
        "counts": {
            "questions": len(records),
            "errors": len(records) - len(answered),
            "refused": sum(r["refused"] for r in answered),
            "with_invalid_citations": sum(bool(r["invalid_citations"]) for r in answered),
            "with_invented_urls": sum(bool(r["invented_urls"]) for r in answered),
            "answers_per_model": models,
        },
        "diagnostic": {
            "latency_ms": {  # llm and total over answered questions only
                "retrieve": spread([r["timings_ms"]["total"] for r in records]),
                "llm": spread([r["llm_ms"] for r in answered]),
                "total": spread([r["timings_ms"]["total"] + r["llm_ms"] for r in answered]),
            },
            "input_tokens_total": sum(r["input_tokens"] for r in records),
            "output_tokens_total": sum(r["output_tokens"] for r in records),
        },
    }


def compute_metrics(records: list[dict], with_generation: bool) -> dict:
    latencies = [record["timings_ms"]["total"] for record in records]
    metrics = {
        "retrieval": {
            "recall_at_6_all": recall(records, "hit_at_6"),
            "recall_at_6_in_corpus": recall([r for r in records if r["in_corpus"]], "hit_at_6"),
            "recall_at_6_not_in_corpus": recall([r for r in records if not r["in_corpus"]], "hit_at_6"),
        },
        "diagnostic": {
            "candidate_recall": recall(records, "candidate_hit"),
            "latency_ms_median": statistics.median(latencies),
            f"latency_ms_p{LATENCY_PERCENTILE}": percentile(latencies, LATENCY_PERCENTILE),
        },
    }
    if with_generation:
        metrics["generation"] = generation_metrics(records)
    return metrics


def format_share(entry: dict) -> str:
    return "n/a" if entry["value"] is None else f"{entry['value']:.3f}"


def print_report(metrics: dict, records: list[dict]) -> None:
    retrieval_metrics = metrics["retrieval"]
    print("== Headline: Recall@6")
    for label, key in (("all", "all"), ("in_corpus=true", "in_corpus"), ("in_corpus=false", "not_in_corpus")):
        entry = retrieval_metrics[f"recall_at_6_{key}"]
        print(f"  {label}: {format_share(entry)} (n={entry['n']})")
    diagnostic = metrics["diagnostic"]
    print("== Diagnostic only (not headline metrics)")
    print(f"  candidate recall (gold reached reranker): {format_share(diagnostic['candidate_recall'])}")
    print(f"  retrieval latency median: {diagnostic['latency_ms_median']:.0f} ms")
    print(f"  retrieval latency p{LATENCY_PERCENTILE}: {diagnostic[f'latency_ms_p{LATENCY_PERCENTILE}']:.0f} ms")
    if "generation" in metrics:
        print_generation_report(metrics["generation"])

    misses = [r for r in records if not r["hit_at_6"]]
    misses.sort(key=lambda r: not r["in_corpus"])  # stable: in_corpus=true first, file order kept
    print(f"== {WORST_COUNT} worst (misses: {len(misses)})")
    for record in misses[:WORST_COUNT]:
        print(f"- [{record['id']}] in_corpus={record['in_corpus']} {record['question']}")
        for url in record["gold_urls"]:
            print(f"    gold: {url}")
        for row in record["retrieved"][:WORST_TOP_URLS]:
            print(f"    got:  {row['url']}")


def format_ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0f} ms"


def print_generation_report(generation: dict) -> None:
    print("== Headline: citation hit rate (a cited url is a gold url; errors count as misses)")
    for label, key in (("all", "all"), ("in_corpus=true", "in_corpus"), ("in_corpus=false", "not_in_corpus")):
        entry = generation["headline"][f"citation_hit_rate_{key}"]
        print(f"  {label}: {format_share(entry)} (n={entry['n']})")
    counts = generation["counts"]
    print("== Counts (explain the citation hit rate; not scores)")
    print(f"  errors (all models failed): {counts['errors']} / {counts['questions']}")
    print(f"  refused: {counts['refused']}")
    print(f"  answers with invalid citations: {counts['with_invalid_citations']}")
    print(f"  answers with invented urls: {counts['with_invented_urls']}")
    for model, count in sorted(counts["answers_per_model"].items()):
        print(f"  answered by {model}: {count}")
    diagnostic = generation["diagnostic"]
    print("== Diagnostic only (not headline metrics)")
    for stage, entry in diagnostic["latency_ms"].items():
        print(
            f"  {stage} latency (n={entry['n']}): median {format_ms(entry['median'])}, "
            f"p{LATENCY_PERCENTILE} {format_ms(entry[f'p{LATENCY_PERCENTILE}'])}"
        )
    print(f"  tokens: input {diagnostic['input_tokens_total']}, output {diagnostic['output_tokens_total']}")


def load_answer_fn(llm_chain: str):
    """Set LLM_CHAIN, then import generate (and so llm), so the chain is pinned for the whole run."""
    os.environ[LLM_CHAIN_ENV] = llm_chain
    from generate import answer
    from llm import parse_chain

    parse_chain(llm_chain)  # unknown provider / bad format -> ValueError before any question runs
    return answer


def candidate_cap(value: str) -> int | str:
    """--candidate-chunks-per-page: an int >= 1, or NO_CANDIDATE_CAP."""
    if value == NO_CANDIDATE_CAP:
        return value
    if not value.isdigit() or int(value) < 1:
        raise argparse.ArgumentTypeError(f"must be an int >= 1 or {NO_CANDIDATE_CAP}, got {value!r}")
    return int(value)


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure retrieval Recall@6 on quality/eval/data/questions.json")
    parser.add_argument("--limit", type=int, help="evaluate only the first N questions")
    parser.add_argument("--fresh", action="store_true", help="delete the partial results file first")
    parser.add_argument("--tag", help="write quality/eval/results/results_<tag>.json and quality/eval/results/results_<tag>.partial.jsonl")
    parser.add_argument("--embedding", choices=tuple(retrieval.EMBEDDINGS), help="dense embedding and collection")
    parser.add_argument("--rerank-model", help="FastEmbed TextCrossEncoder model name, or none")
    parser.add_argument("--candidates", type=int, help="RRF-fused chunks sent to the reranker")
    parser.add_argument("--max-per-url", type=int, help="max chunks per URL in the final top-6")
    parser.add_argument("--query-instruction", choices=("on", "off"), help="embedding's query prefix for dense search")
    parser.add_argument("--bm25-tokenizer", choices=tuple(retrieval.BM25_TOKENIZERS), help="BM25 tokenizer")
    parser.add_argument("--search-depth", type=int, help="results taken from BM25 and from dense before RRF")
    parser.add_argument(
        "--candidate-chunks-per-page",
        type=candidate_cap,
        help=f"max candidates per URL before the rerank cut: an int >= 1, or {NO_CANDIDATE_CAP}",
    )
    parser.add_argument(
        "--one-chunk-per-page", action="store_true", default=None, help="alias for --candidate-chunks-per-page 1"
    )
    parser.add_argument(
        "--near-duplicates", choices=retrieval.NEAR_DUPLICATE_MODES, help="keep or collapse near-duplicate candidates"
    )
    parser.add_argument("--with-generation", action="store_true", help="also answer each question (no cache)")
    parser.add_argument("--llm-chain", help=f"provider:model[,provider:model] (default: {DEFAULT_EVAL_CHAIN})")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be >= 1")
    if args.llm_chain and not args.with_generation:
        raise ValueError("--llm-chain needs --with-generation")
    llm_chain = (args.llm_chain or DEFAULT_EVAL_CHAIN) if args.with_generation else None
    answer_fn = load_answer_fn(llm_chain) if llm_chain else None
    partial_path, results_path = output_paths(args.tag)
    candidate_kwargs = {}  # left out when not given: None would mean "no cap"
    if args.candidate_chunks_per_page is not None:
        cap = args.candidate_chunks_per_page
        candidate_kwargs["candidate_chunks_per_page"] = None if cap == NO_CANDIDATE_CAP else cap
    retrieval.configure(
        embedding=args.embedding,
        rerank_model=args.rerank_model,
        rerank_candidates=args.candidates,
        max_chunks_per_url=args.max_per_url,
        use_query_instruction=None if args.query_instruction is None else args.query_instruction == "on",
        bm25_tokenizer=args.bm25_tokenizer,
        search_depth=args.search_depth,
        one_chunk_per_page=args.one_chunk_per_page,
        near_duplicates=args.near_duplicates,
        **candidate_kwargs,
    )
    config = run_config(llm_chain)
    print(f"config: {config}")
    if llm_chain:
        print(f"llm chain: {llm_chain}")

    questions = load_questions(QUESTIONS_PATH)
    if args.limit is not None:
        questions = questions[: args.limit]
    if args.fresh and partial_path.exists():
        partial_path.unlink()
    done = load_partial(partial_path, {q["id"]: q for q in questions}, config)
    todo = [q for q in questions if q["id"] not in done]
    print(f"questions: {len(questions)}, already done: {len(questions) - len(todo)}, to run: {len(todo)}")

    if todo:
        retrieval.warm_up()
    with partial_path.open("a", encoding="utf-8") as partial:
        for count, question in enumerate(todo, start=1):
            record = evaluate_question(question, answer_fn)
            partial.write(json.dumps({**record, RUN_CONFIG_KEY: config}, ensure_ascii=False) + "\n")
            partial.flush()
            done[record["id"]] = record
            line = f"evaluated {count} / {len(todo)}: {record['id']} hit_at_6={record['hit_at_6']}"
            if answer_fn is not None:
                outcome = "error" if record["error"] else f"citation_hit={record['citation_hit']} by {record['model']}"
                line += f" {outcome}"
            print(line)

    records = [done[q["id"]] for q in questions]
    metrics = compute_metrics(records, answer_fn is not None)
    print_report(metrics, records)

    output = {
        "corpus_version": os.environ.get("CORPUS_VERSION", DEFAULT_CORPUS_VERSION),
        "run_at": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "metrics": metrics,
        "questions": records,
    }
    results_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {results_path.relative_to(ROOT)} ({len(records)} questions)")


if __name__ == "__main__":
    main()
