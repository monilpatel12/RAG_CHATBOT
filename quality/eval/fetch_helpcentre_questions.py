"""Build quality/eval/data/questions.json from real IRCC HelpCentre questions.

Each HelpCentre answer page (answer.asp?qnum=...) has the question as its <h1> and links
to the canada.ca pages the answer relies on. Those links are the "gold" URLs for Recall@6.

Site structure (checked Dec 5, 2026; questions-answers-by-topic.asp is now an empty shell):
  index-a-z-can.asp  ->  results-by-topic.asp?top=N  ->  answer.asp?qnum=X&top=N
"""

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from urllib.parse import parse_qs, urljoin, urlsplit, urlunsplit

import requests
from bs4 import BeautifulSoup, NavigableString
from protego import Protego

EVAL_DIR = Path(__file__).resolve().parent
ROOT = EVAL_DIR.parents[1]  # project root (quality/eval/ is in quality/)
QUESTIONS_PATH = EVAL_DIR / "data" / "questions.json"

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

ANSWER_KEY = "official_answer"
ANSWER_END_CLASS = "pagedetails"  # feedback widget and "Date modified"; nothing after it is answer text
ANSWER_SKIPPED_TAGS = ("form", "script", "style", "noscript", "template")
ANSWER_BLOCK_TAGS = (
    "p", "li", "ul", "ol", "dt", "dd", "td", "th", "h2", "h3", "h4", "h5", "h6",
    "summary", "details", "blockquote", "figcaption", "caption", "section", "div", "main",
)  # fmt: skip
SEE_ALSO_RE = re.compile(r"see also\s*:?", re.IGNORECASE)
SEE_ALSO_MAX_PLAIN_CHARS = 30  # unlinked text allowed per piece of a link list, e.g. "(PDF, 1.2 MB)"
THIN_ANSWER_CHARS = 80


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


def question_heading(main, url: str) -> tuple:
    """(<h1> tag, its text with whitespace collapsed)."""
    heading = main.find("h1")
    if heading is None or not heading.get_text(strip=True):
        raise ValueError(f"no question <h1> in {url}")
    return heading, " ".join(heading.get_text(" ", strip=True).split())


def without_see_also(pieces: list[tuple]) -> list[tuple]:
    """Cut a closing "See also" list. A "See also" followed by real text is part of the answer and stays."""
    marks = [i for i, (_, text, _) in enumerate(pieces) if SEE_ALSO_RE.fullmatch(text.strip())]
    if not marks:
        return pieces
    tail = pieces[marks[-1] + 1 :]
    only_links = all(linked or len(text.strip()) <= SEE_ALSO_MAX_PLAIN_CHARS for _, text, linked in tail)
    return pieces[: marks[-1]] if only_links else pieces


def extract_answer(main, heading) -> str:
    """Text in <main> after the <h1>, one line per block, whatever the wrapper elements are."""
    for line_break in main.find_all("br"):
        line_break.replace_with("\n")
    pieces: list[tuple] = []  # (nearest block element, text, inside a link)
    for node in heading.find_all_next(string=True):
        parents = list(node.parents)
        if not any(parent is main for parent in parents):
            break  # past the end of <main>
        if any(ANSWER_END_CLASS in (parent.get("class") or []) for parent in parents):
            break
        if type(node) is not NavigableString or any(parent is heading for parent in parents):
            continue  # comments, scripts, the question itself
        if any(parent.name in ANSWER_SKIPPED_TAGS for parent in parents):
            continue
        block = next(parent for parent in parents if parent.name in ANSWER_BLOCK_TAGS)
        if not node.strip() and not (pieces and pieces[-1][0] is block):
            continue  # whitespace between blocks; inside a block it separates words
        pieces.append((block, str(node), any(parent.name == "a" for parent in parents)))
    lines: list[str] = []
    previous = None
    for block, text, _ in without_see_also(pieces):
        if block is previous:
            lines[-1] += text
        else:
            lines.append(text)
        previous = block
    return "\n".join(" ".join(line.split()) for line in lines)


def read_answer(fetcher: Fetcher, url: str) -> tuple[str, list[str]]:
    main = main_region(fetcher.get(url), url)
    _, question = question_heading(main, url)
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


def fetch_official_answer(fetcher: Fetcher, record: dict) -> str:
    url = record["source_url"]
    main = main_region(fetcher.get(url), url)
    heading, question = question_heading(main, url)
    if question != record["question"]:
        raise ValueError(f"page <h1> is now {question!r}")
    answer = extract_answer(main, heading)
    if not answer:
        raise ValueError("answer text is empty")
    return answer


def add_answers(path: Path) -> None:
    """Store official_answer for every question that has none. No other field changes."""
    records = load_questions(path)
    no_source = [record["id"] for record in records if not record.get("source_url")]
    if no_source:
        raise ValueError(f"{path} has no source_url for: {', '.join(no_source)}")
    todo = [record for record in records if not record.get(ANSWER_KEY)]
    failed: list[str] = []
    added = 0
    try:
        fetcher = Fetcher() if todo else None
        for count, record in enumerate(todo, start=1):
            try:
                record[ANSWER_KEY] = fetch_official_answer(fetcher, record)
            except (PermissionError, RuntimeError, ValueError, requests.RequestException) as error:
                failed.append(record["id"])
                print(f"failed {record['id']}: {error}")
                continue
            added += 1
            print(f"fetched {count} / {len(todo)}: {record['id']}")
    finally:
        if added:  # also after Ctrl+C, so a re-run only fetches the rest
            write_questions(path, records)
    thin = [r["id"] for r in records if r.get(ANSWER_KEY) and len(r[ANSWER_KEY]) < THIN_ANSWER_CHARS]
    print(f"added: {added}")
    print(f"skipped (already had an answer): {len(records) - len(todo)}")
    print(f"failed: {len(failed)} {' '.join(failed)}")
    print(f"answers under {THIN_ANSWER_CHARS} characters: {len(thin)} {' '.join(thin)}")
    if failed:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build quality/eval/data/questions.json from IRCC HelpCentre")
    parser.add_argument("--target", type=int, default=TARGET_QUESTIONS, help="questions to keep")
    parser.add_argument("--max-topics", type=int, help="only read this many topic pages (quick test)")
    parser.add_argument("--out", type=Path, default=QUESTIONS_PATH)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--recompute-in-corpus",
        action="store_true",
        help="only refresh in_corpus in --out against the current corpus (no web requests)",
    )
    mode.add_argument(
        "--add-answers",
        action="store_true",
        help=f"only fetch the missing {ANSWER_KEY} texts for the questions already in --out",
    )
    args = parser.parse_args()
    if args.recompute_in_corpus:
        recompute_in_corpus(args.out)
        return
    if args.add_answers:
        add_answers(args.out)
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
