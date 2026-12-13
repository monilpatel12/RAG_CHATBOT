"""Build eval/questions.json from real IRCC HelpCentre questions.

Each HelpCentre answer page (answer.asp?qnum=...) has the question as its <h1> and links
to the canada.ca pages the answer relies on. Those links are the "gold" URLs for Recall@6.

Site structure (checked Dec 5, 2026; questions-answers-by-topic.asp is now an empty shell):
  index-a-z-can.asp  ->  results-by-topic.asp?top=N  ->  answer.asp?qnum=X&top=N
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from urllib.parse import parse_qs, urljoin, urlsplit, urlunsplit

import requests
from bs4 import BeautifulSoup
from protego import Protego

EVAL_DIR = Path(__file__).resolve().parent
ROOT = EVAL_DIR.parent
QUESTIONS_PATH = EVAL_DIR / "questions.json"

HELPCENTRE_ROOT = "https://ircc.canada.ca/english/helpcentre/"
TOPICS_INDEX_URL = HELPCENTRE_ROOT + "index-a-z-can.asp"
ROBOTS_URL = "https://ircc.canada.ca/robots.txt"
USER_AGENT = (
    "IRCC-RAG-bot/1.0 (research crawl; respects robots.txt; "
    "+https://www.canada.ca/en/immigration-refugees-citizenship.html)"
)
DOWNLOAD_DELAY_SECONDS = 1
REQUEST_TIMEOUT_SECONDS = 60
TARGET_QUESTIONS = 100
SAMPLE_SEED = 42

GOLD_HOST = "www.canada.ca"
GOLD_PAGE_PREFIX = "/en/immigration-refugees-citizenship/"
GOLD_EXCLUDED_PREFIX = "/en/immigration-refugees-citizenship/corporate/"
GOLD_PDF_PREFIX = "/content/dam/ircc/"
GOLD_PDF_LANGUAGE_PART = "/english/"


def canonicalize(url: str) -> str:
    """Same form on both sides of every URL comparison (gold vs retrieved)."""
    parts = urlsplit(url.strip())
    scheme = "https" if parts.scheme.lower() in ("http", "https") else parts.scheme.lower()
    host = parts.netloc.lower()
    if host == "canada.ca":
        host = GOLD_HOST
    return urlunsplit((scheme, host, parts.path, "", ""))


def is_gold_url(url: str) -> bool:
    parts = urlsplit(url)
    if parts.netloc != GOLD_HOST:
        return False
    path = parts.path.lower()
    if path.startswith(GOLD_PAGE_PREFIX):
        return not path.startswith(GOLD_EXCLUDED_PREFIX) and path.endswith(".html")
    return path.startswith(GOLD_PDF_PREFIX) and GOLD_PDF_LANGUAGE_PART in path and path.endswith(".pdf")


class Fetcher:
    def __init__(self) -> None:
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self.robots = self._load_robots()
        self.requests_made = 0

    def _load_robots(self) -> Protego:
        response = self.session.get(ROBOTS_URL, timeout=REQUEST_TIMEOUT_SECONDS)
        if response.status_code != 200:
            raise RuntimeError(f"robots.txt returned status {response.status_code}")
        return Protego.parse(response.text)

    def get(self, url: str) -> BeautifulSoup:
        if not self.robots.can_fetch(url, USER_AGENT):
            raise PermissionError(f"robots.txt disallows {url}")
        for attempt in (1, 2):
            time.sleep(DOWNLOAD_DELAY_SECONDS)
            self.requests_made += 1
            try:
                response = self.session.get(url, timeout=REQUEST_TIMEOUT_SECONDS)
            except requests.Timeout:
                if attempt == 1:
                    continue
                raise
            if response.status_code == 429 and attempt == 1:
                continue
            if response.status_code != 200:
                raise RuntimeError(f"status {response.status_code} for {url}")
            # Pages declare utf-8 in <meta>; pass bytes so BeautifulSoup uses it.
            return BeautifulSoup(response.content, "html.parser")
        raise RuntimeError(f"failed after retry: {url}")


def main_region(soup: BeautifulSoup, url: str):
    main = soup.find("main")
    if main is None:
        raise ValueError(f"no <main> in {url}")
    return main


def topic_urls(fetcher: Fetcher) -> list[str]:
    main = main_region(fetcher.get(TOPICS_INDEX_URL), TOPICS_INDEX_URL)
    topics: dict[str, str] = {}
    for tag in main.find_all("a", href=True):
        url = urljoin(TOPICS_INDEX_URL, tag["href"])
        if "results-by-topic.asp" not in url:
            continue
        top = parse_qs(urlsplit(url).query).get("top", [""])[0]
        if top:
            topics.setdefault(top, f"{HELPCENTRE_ROOT}results-by-topic.asp?top={top}")
    if not topics:
        raise RuntimeError(f"no topic links found on {TOPICS_INDEX_URL}; the site layout changed")
    return [topics[key] for key in sorted(topics, key=int)]


def answer_urls(fetcher: Fetcher, topics: list[str]) -> dict[str, str]:
    """qnum -> answer URL, de-duplicated across topics (first topic wins)."""
    answers: dict[str, str] = {}
    for topic_url in topics:
        main = main_region(fetcher.get(topic_url), topic_url)
        for tag in main.find_all("a", href=True):
            url = urljoin(topic_url, tag["href"])
            if "answer.asp" not in url:
                continue
            qnum = parse_qs(urlsplit(url).query).get("qnum", [""])[0]
            if qnum:
                answers.setdefault(qnum, url)
    if not answers:
        raise RuntimeError("no answer links found on any topic page")
    return answers


def read_answer(fetcher: Fetcher, url: str) -> tuple[str, list[str]]:
    main = main_region(fetcher.get(url), url)
    heading = main.find("h1")
    if heading is None or not heading.get_text(strip=True):
        raise ValueError(f"no question <h1> in {url}")
    question = " ".join(heading.get_text(" ", strip=True).split())
    gold: dict[str, None] = {}
    for tag in main.find_all("a", href=True):
        link = canonicalize(urljoin(url, tag["href"]))
        if is_gold_url(link):
            gold.setdefault(link, None)
    return question, list(gold)


def corpus_urls() -> set[str]:
    sys.path.insert(0, str(ROOT))
    from ingest import load_config, postgres_connect

    with postgres_connect(load_config()) as conn, conn.cursor() as cur:
        cur.execute("SELECT DISTINCT url FROM chunks")
        urls = {canonicalize(row["url"]) for row in cur.fetchall()}
    if not urls:
        raise RuntimeError("postgres chunks table is empty; run ingest first")
    return urls


def load_questions(path: Path) -> list[dict]:
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError(f"{path} must be a non-empty JSON list")
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"{path} entry {index} is not an object")
        if not isinstance(record.get("id"), str) or not record["id"]:
            raise ValueError(f"{path} entry {index} has no id")
        gold = record.get("gold_urls")
        if not isinstance(gold, list) or not gold or not all(isinstance(url, str) for url in gold):
            raise ValueError(f"{path} {record['id']}: gold_urls must be a non-empty list of strings")
        if not isinstance(record.get("in_corpus"), bool):
            raise ValueError(f"{path} {record['id']}: in_corpus must be true or false")
    return records


def write_questions(path: Path, records: list[dict]) -> None:
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def recompute_in_corpus(path: Path) -> None:
    """Refresh in_corpus against the current Postgres corpus. Only in_corpus changes."""
    records = load_questions(path)
    in_corpus_urls = corpus_urls()
    before = sum(record["in_corpus"] for record in records)
    changed: list[tuple[str, bool, bool]] = []
    for record in records:
        old = record["in_corpus"]
        new = any(canonicalize(url) in in_corpus_urls for url in record["gold_urls"])
        record["in_corpus"] = new
        if new != old:
            changed.append((record["id"], old, new))
    write_questions(path, records)
    after = sum(record["in_corpus"] for record in records)
    total = len(records)
    print(f"questions: {total} -> {path}")
    print(f"corpus urls: {len(in_corpus_urls)}")
    print(f"in_corpus before: true {before}, false {total - before}")
    print(f"in_corpus after:  true {after}, false {total - after}")
    print(f"changed: {len(changed)}")
    for question_id, old, new in changed:
        print(f"  {question_id}: {str(old).lower()} -> {str(new).lower()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build eval/questions.json from IRCC HelpCentre")
    parser.add_argument("--target", type=int, default=TARGET_QUESTIONS, help="questions to keep")
    parser.add_argument("--max-topics", type=int, help="only read this many topic pages (quick test)")
    parser.add_argument("--out", type=Path, default=QUESTIONS_PATH)
    parser.add_argument(
        "--recompute-in-corpus",
        action="store_true",
        help="only refresh in_corpus in --out against the current corpus (no web requests)",
    )
    args = parser.parse_args()
    if args.recompute_in_corpus:
        recompute_in_corpus(args.out)
        return
    if args.target < 1:
        raise ValueError("--target must be >= 1")

    in_corpus_urls = corpus_urls()
    fetcher = Fetcher()
    topics = topic_urls(fetcher)
    if args.max_topics:
        topics = topics[: args.max_topics]
    answers = answer_urls(fetcher, topics)
    print(f"topics: {len(topics)}")
    print(f"unique questions listed: {len(answers)}")

    # Deterministic, unbiased sample: shuffle all qnums with a fixed seed, then read
    # answers in that order until enough have at least one gold URL.
    order = sorted(answers, key=int)
    random.Random(SAMPLE_SEED).shuffle(order)
    records: list[dict] = []
    fetched = 0
    no_gold = 0
    for qnum in order:
        if len(records) >= args.target:
            break
        question, gold_urls = read_answer(fetcher, answers[qnum])
        fetched += 1
        if not gold_urls:
            no_gold += 1
            continue
        records.append(
            {
                "id": f"hc-{qnum}",
                "question": question,
                "source_url": answers[qnum],
                "gold_urls": gold_urls,
                "in_corpus": any(url in in_corpus_urls for url in gold_urls),
            }
        )
        print(f"kept {len(records)} / {args.target}: {question[:70]}")

    if not records:
        raise RuntimeError("no question had a gold URL")
    args.out.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    in_corpus = sum(record["in_corpus"] for record in records)
    print(f"answer pages fetched: {fetched}")
    print(f"skipped (no canada.ca IRCC link): {no_gold}")
    print(f"written: {len(records)} -> {args.out}")
    print(f"in_corpus true: {in_corpus}, false: {len(records) - in_corpus}")
    print(f"requests made: {fetcher.requests_made}")


if __name__ == "__main__":
    main()
