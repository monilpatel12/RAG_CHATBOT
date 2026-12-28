"""Download IRCC HelpCentre answer pages into data/raw/ as doc_type helpcentre_qa.

Site structure (PROJECT_CONTEXT.md "Phase 4"):
  index-a-z-can.asp  ->  results-by-topic.asp?top=N  ->  answer.asp?qnum=X&top=N
The topic and answer link parsing is reused from quality/eval/fetch_helpcentre_questions.py.
Each answer is fetched once, as answer.asp?qnum=X (no &top=N, so a question listed under
several topics has one URL), and saved raw: <stem>.html (the bytes) + <stem>.json (sidecar).
The pages are UTF-8 although the HTTP header says ISO-8859-1, so only bytes are stored and
everything that reads them decodes UTF-8 explicitly.

Hold-out (prevents eval leakage): a qnum used by quality/eval/data/questions.json or
quality/eval/data/testset.json is never requested or saved. chunk.py checks the same qnums again,
and also skips any answer whose question text equals an eval question (held_out_questions).

Resumable: qnums already saved in data/raw/ are skipped (never re-fetched), and at most
MAX_FETCH_PER_RUN answer pages are requested per run (the index and topic pages are read every
run). Failures are not recorded, so the next run retries them.

Crash-safe save: both files are written as .tmp, then the sidecar is renamed into place, then
the html. A run first finishes or clears what an interrupted save left (recover_partial_saves),
so parse.py never meets an html without its sidecar.

answer_page() is the one answer-page check: the fetcher runs it before saving and parse.py
before parsing. parse.py and chunk.py load this file by path.
"""

import argparse
import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # quality/eval/ holds the shared HelpCentre link parsing
from quality.eval.fetch_helpcentre_questions import (  # noqa: E402
    HELPCENTRE_ROOT,
    Fetcher,
    USER_AGENT,
    answer_urls,
    extract_answer,  # used by parse.py through this module
    main_region,
    question_heading,
    topic_urls,
)

RAW_DIR = ROOT / "data" / "raw"
EVAL_DIR = ROOT / "quality" / "eval"
QUESTIONS_PATH = EVAL_DIR / "data" / "questions.json"  # list of {id: "hc-<qnum>", source_url: ...answer.asp?qnum=...}
TESTSET_PATH = EVAL_DIR / "data" / "testset.json"  # {questions: [{id: "hc-<qnum>" or "m-<n>", source: ...}]}
TESTSET_HELPCENTRE_SOURCE = "helpcentre"

DOC_TYPE = "helpcentre_qa"
CATEGORY = "Help Centre"
PAGE_ENCODING = "utf-8"
ANSWER_URL_TEMPLATE = HELPCENTRE_ROOT + "answer.asp?qnum={qnum}"
ANSWER_PAGE = "answer.asp"
QNUM_PARAM = "qnum"
QNUM_ID_PREFIX = "hc-"
# Any answer.asp?...qnum=X written anywhere in the eval files, whatever the field name.
QNUM_IN_TEXT_RE = re.compile(r"answer\.asp\?[^\s\"']*?\bqnum=([0-9]+)", re.IGNORECASE)
RAW_STEM_PREFIX = "english-helpcentre-answer-qnum-"  # + <qnum as listed>-<sha256 first 8>
TMP_SUFFIX = ".tmp"  # <stem>.html.tmp / <stem>.json.tmp while a save is in progress
ORPHAN_SUFFIX = ".orphan"  # <stem>.html.orphan: an html left without a sidecar, kept, not parsed
# Eval question text vs HelpCentre titles: casefold, curly quotes made straight, whitespace
# collapsed, trailing punctuation stripped.
QUESTION_TRAILING_PUNCTUATION = " ?.!:;,"
QUOTE_TRANSLATION = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'})
HASH_PREFIX_LENGTH = 8
MIN_BODY_BYTES = 1000
# schema.org FAQPage microdata around every answer; the Help Centre home page has none.
ANSWER_MARKER_ATTRIBUTE = "itemprop"
ANSWER_MARKER_VALUE = "acceptedAnswer"
DOWNLOAD_DELAY_SECONDS = 1  # used by the shared Fetcher (its own constant has the same value)
REQUEST_TIMEOUT_SECONDS = 60
MAX_ATTEMPTS = 2
TOO_MANY_REQUESTS = 429
SERVER_ERROR_MIN = 500
MAX_FETCH_PER_RUN = 1000  # answer pages requested per run; the next run continues


def qnum_key(qnum: str) -> str:
    """One form per question for every comparison: the site lists some qnums zero-padded
    ("007") and the eval ids keep that form, so "007" and "7" are treated as the same."""
    text = str(qnum).strip()
    if not text.isdigit():
        raise ValueError(f"qnum is not a number: {qnum!r}")
    return str(int(text))


def qnum_in_url(url: str) -> str | None:
    """The qnum of a HelpCentre answer.asp URL, as written; None for any other URL."""
    parts = urlsplit(url.strip())
    if not parts.path.lower().endswith(ANSWER_PAGE):
        return None
    values = parse_qs(parts.query).get(QNUM_PARAM, [])
    if len(values) != 1 or not values[0].strip():
        raise ValueError(f"answer URL needs exactly one qnum: {url}")
    return values[0].strip()


def answer_url(qnum: str) -> str:
    return ANSWER_URL_TEMPLATE.format(qnum=qnum)


def qnums_in_text(path: Path) -> set[str]:
    return {qnum_key(match) for match in QNUM_IN_TEXT_RE.findall(path.read_text(encoding="utf-8"))}


def questions_qnums(path: Path) -> set[str]:
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError(f"{path} must be a non-empty JSON list")
    keys: set[str] = set()
    for index, record in enumerate(records):
        record_id = str(record.get("id", ""))
        source_qnum = qnum_in_url(str(record.get("source_url", ""))) if record.get("source_url") else None
        if not record_id.startswith(QNUM_ID_PREFIX) and source_qnum is None:
            raise ValueError(f"{path.name} entry {index}: no hc-<qnum> id and no answer.asp source_url")
        if record_id.startswith(QNUM_ID_PREFIX):
            keys.add(qnum_key(record_id[len(QNUM_ID_PREFIX) :]))
        if source_qnum is not None:
            keys.add(qnum_key(source_qnum))
    return keys | qnums_in_text(path)


def testset_qnums(path: Path) -> set[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    records = data.get("questions") if isinstance(data, dict) else None
    if not isinstance(records, list) or not records:
        raise ValueError(f"{path} must be an object with a non-empty 'questions' list")
    keys: set[str] = set()
    for index, record in enumerate(records):
        record_id = str(record.get("id", ""))
        if record_id.startswith(QNUM_ID_PREFIX):
            keys.add(qnum_key(record_id[len(QNUM_ID_PREFIX) :]))
        elif record.get("source") == TESTSET_HELPCENTRE_SOURCE:
            raise ValueError(f"{path.name} entry {index}: HelpCentre question without an hc-<qnum> id")
    return keys | qnums_in_text(path)


def normalize_question(text: str) -> str:
    collapsed = " ".join(str(text).translate(QUOTE_TRANSLATION).casefold().split())
    return collapsed.rstrip(QUESTION_TRAILING_PUNCTUATION)


def held_out_questions(verbose: bool = True) -> set[str]:
    """Normalized text of every eval question (question and earlier turns), from both files."""
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    testset = json.loads(TESTSET_PATH.read_text(encoding="utf-8"))["questions"]
    texts = [record["question"] for record in questions + testset]
    texts += [turn for record in testset for turn in record.get("turns", [])]
    if not all(isinstance(text, str) and text.strip() for text in texts):
        raise ValueError("an eval question or turn is empty or not a string")
    held = {normalize_question(text) for text in texts}
    if verbose:
        print(f"hold-out question texts: {len(held)} (from {len(texts)} questions and turns)")
    return held


def held_out_qnums(verbose: bool = True) -> set[str]:
    """qnum keys used by the eval files. Missing or unreadable files fail the run."""
    from_questions = questions_qnums(QUESTIONS_PATH)
    from_testset = testset_qnums(TESTSET_PATH)
    held = from_questions | from_testset
    if verbose:
        print(f"hold-out qnums: {QUESTIONS_PATH.name} {len(from_questions)}, "
              f"{TESTSET_PATH.name} {len(from_testset)}, union {len(held)}")
    return held


def tmp_path(path: Path) -> Path:
    return path.with_name(path.name + TMP_SUFFIX)


def recover_partial_saves() -> None:
    """Finish or clear what an interrupted save_answer left in data/raw/:
    - sidecar in place, html still .tmp: the sidecar was renamed last-but-one; finish the
      html rename after checking its sha256 (a mismatch fails the run);
    - .tmp files with no sidecar in place: the page was never saved; the .tmp files are removed
      and the qnum is fetched again;
    - an html with no sidecar (an older save, or a manual copy): renamed to .html.orphan (kept,
      ignored by parse.py) and the qnum is fetched again."""
    completed = cleared = orphans = 0
    for html_tmp in RAW_DIR.glob(f"{RAW_STEM_PREFIX}*.html{TMP_SUFFIX}"):
        html = html_tmp.with_name(html_tmp.name[: -len(TMP_SUFFIX)])
        sidecar = html.with_suffix(".json")
        if sidecar.is_file() and not html.exists():
            expected = json.loads(sidecar.read_text(encoding="utf-8"))["sha256"]
            if hashlib.sha256(html_tmp.read_bytes()).hexdigest() != expected:
                raise ValueError(f"{html_tmp.name}: sha256 does not match {sidecar.name}")
            html_tmp.replace(html)
            completed += 1
        elif not sidecar.is_file():
            html_tmp.unlink()
            cleared += 1
        else:
            raise FileExistsError(f"{html_tmp.name}: both the html and its .tmp exist")
    for json_tmp in RAW_DIR.glob(f"{RAW_STEM_PREFIX}*.json{TMP_SUFFIX}"):
        json_tmp.unlink()  # its sidecar was never put in place, so the page was never saved
        cleared += 1
    for html in RAW_DIR.glob(f"{RAW_STEM_PREFIX}*.html"):
        if not html.with_suffix(".json").is_file():
            html.replace(html.with_name(html.name + ORPHAN_SUFFIX))
            orphans += 1
    print(f"interrupted saves: finished {completed}, cleared {cleared} .tmp files, "
          f"html without sidecar set aside as {ORPHAN_SUFFIX}: {orphans}")


def saved_qnums() -> set[str]:
    """qnum keys that already have a raw answer page with a helpcentre_qa sidecar.
    Run recover_partial_saves() first: a sidecar here must have its html."""
    keys: set[str] = set()
    for path in RAW_DIR.glob(f"{RAW_STEM_PREFIX}*.json"):
        meta = json.loads(path.read_text(encoding="utf-8"))
        if meta.get("doc_type") != DOC_TYPE or not meta.get("qnum"):
            raise ValueError(f"{path.name} is not a {DOC_TYPE} sidecar with a qnum")
        if not path.with_suffix(".html").is_file():
            raise FileNotFoundError(f"{path.name} has no .html next to it")
        keys.add(qnum_key(meta["qnum"]))
    return keys


class RawFetcher(Fetcher):
    """The shared Fetcher (robots.txt, User-Agent, 1 s delay, sequential) with the raw bytes
    kept, and HTML decoded as UTF-8 explicitly instead of trusting the HTTP header."""

    def get_bytes(self, url: str) -> bytes:
        if not self.robots.can_fetch(url, USER_AGENT):
            raise PermissionError(f"robots.txt disallows {url}")
        for attempt in range(1, MAX_ATTEMPTS + 1):
            time.sleep(DOWNLOAD_DELAY_SECONDS)
            self.requests_made += 1
            try:
                response = self.session.get(url, timeout=REQUEST_TIMEOUT_SECONDS)
            except requests.Timeout:
                if attempt < MAX_ATTEMPTS:
                    continue
                raise
            retry = response.status_code == TOO_MANY_REQUESTS or response.status_code >= SERVER_ERROR_MIN
            if retry and attempt < MAX_ATTEMPTS:
                continue
            if response.status_code != 200:
                raise RuntimeError(f"status {response.status_code}")
            return response.content
        raise RuntimeError(f"failed after {MAX_ATTEMPTS} attempts: {url}")

    def get(self, url: str) -> BeautifulSoup:
        return BeautifulSoup(self.get_bytes(url).decode(PAGE_ENCODING), "html.parser")


def answer_page(body: bytes, url: str) -> tuple:
    """(soup, <main>, question <h1>, question text) of a HelpCentre answer page; fails unless
    the bytes are UTF-8 with an answer block and a question <h1> in <main>. An unknown or
    removed qnum returns status 200 with the Help Centre home page (checked Dec 22 with
    qnum=1077), which has an <h1> but no answer block; it must not be saved or parsed."""
    if len(body) <= MIN_BODY_BYTES:
        raise ValueError(f"{url}: only {len(body)} bytes")
    try:
        text = body.decode(PAGE_ENCODING)
    except UnicodeDecodeError as exc:
        raise ValueError(f"{url}: not {PAGE_ENCODING}: {exc}") from exc
    soup = BeautifulSoup(text, "html.parser")
    main = main_region(soup, url)
    if main.find(attrs={ANSWER_MARKER_ATTRIBUTE: ANSWER_MARKER_VALUE}) is None:
        raise ValueError(f"{url}: not an answer page (no {ANSWER_MARKER_ATTRIBUTE}={ANSWER_MARKER_VALUE!r})")
    heading, question = question_heading(main, url)
    return soup, main, heading, question


def save_answer(qnum: str, url: str, listed_url: str | None, body: bytes) -> Path:
    digest = hashlib.sha256(body).hexdigest()
    stem = f"{RAW_STEM_PREFIX}{qnum}-{digest[:HASH_PREFIX_LENGTH]}"
    html = RAW_DIR / f"{stem}.html"
    sidecar = RAW_DIR / f"{stem}.json"
    tmp_path(html).write_bytes(body)
    meta = {
        "url": url,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "sha256": digest,
        "doc_type": DOC_TYPE,
        "category": CATEGORY,
        "qnum": qnum,
        "listed_url": listed_url,
        "encoding": PAGE_ENCODING,
    }
    tmp_path(sidecar).write_text(json.dumps(meta) + "\n", encoding="utf-8")
    # Sidecar first: a crash between the two renames leaves sidecar + html.tmp, which
    # recover_partial_saves finishes; parse.py only reads *.html, so it never sees a half save.
    tmp_path(sidecar).replace(sidecar)
    tmp_path(html).replace(html)
    return sidecar


def listed_answers(fetcher: RawFetcher, max_topics: int | None) -> dict[str, tuple[str, str]]:
    """qnum key -> (qnum as listed, listed URL), from the index and topic pages."""
    topics = topic_urls(fetcher)
    print(f"topics on the index: {len(topics)}")
    if max_topics is not None:
        topics = topics[:max_topics]
        print(f"topics read this run (--max-topics): {len(topics)}")
    listed = answer_urls(fetcher, topics)  # qnum as listed -> URL, first topic wins
    answers: dict[str, tuple[str, str]] = {}
    for qnum, url in listed.items():
        answers.setdefault(qnum_key(qnum), (qnum, url))
    print(f"qnums listed: {len(listed)}")
    print(f"  same qnum written two ways (e.g. 007 and 7), merged: {len(listed) - len(answers)}")
    return answers


def requested_answers(qnums: list[str]) -> dict[str, tuple[str, None]]:
    answers: dict[str, tuple[str, None]] = {}
    for qnum in qnums:
        answers.setdefault(qnum_key(qnum), (qnum.strip(), None))
    print(f"qnums given with --qnum: {len(answers)} (index and topic pages not read)")
    return answers


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max", type=int, default=MAX_FETCH_PER_RUN,
                        help=f"most answer pages requested this run (default {MAX_FETCH_PER_RUN})")
    parser.add_argument("--max-topics", type=int, help="only read this many topic pages (quick test)")
    parser.add_argument("--qnum", action="append", default=[],
                        help="fetch only this qnum (repeatable); skips the index and topic pages")
    args = parser.parse_args()
    if args.max < 1:
        parser.error("--max must be at least 1")
    if args.max_topics is not None and args.max_topics < 1:
        parser.error("--max-topics must be at least 1")
    if args.qnum and args.max_topics is not None:
        parser.error("--qnum and --max-topics cannot be combined")
    return args


def main() -> None:
    args = parse_args()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    held = held_out_qnums()
    recover_partial_saves()
    saved = saved_qnums()
    print(f"already saved in {RAW_DIR.name}/: {len(saved)}")
    fetcher = RawFetcher()  # reads robots.txt first
    answers = requested_answers(args.qnum) if args.qnum else listed_answers(fetcher, args.max_topics)

    held_out: list[str] = []
    already_saved = 0
    skipped_robots = 0
    todo: list[tuple[str, str, str | None]] = []  # (qnum as listed, fetch URL, listed URL)
    for key in sorted(answers, key=int):
        qnum, listed_url = answers[key]
        url = answer_url(qnum)
        if key in held:
            held_out.append(qnum)  # checked before anything else: never requested
        elif key in saved:
            already_saved += 1
        elif not fetcher.robots.can_fetch(url, USER_AGENT):
            skipped_robots += 1
            print(f"robots {url}")
        else:
            todo.append((qnum, url, listed_url))

    batch = todo[: args.max]
    downloaded = 0
    failed: list[str] = []
    for qnum, url, listed_url in batch:
        try:
            body = fetcher.get_bytes(url)
            answer_page(body, url)
        except (PermissionError, RuntimeError, ValueError, requests.RequestException) as exc:
            failed.append(qnum)
            print(f"failed qnum {qnum}: {type(exc).__name__}: {exc}")
            continue
        sidecar = save_answer(qnum, url, listed_url, body)
        downloaded += 1
        print(f"saved {downloaded} / {len(batch)}: qnum {qnum} -> {sidecar.name}")

    print(f"qnums considered: {len(answers)}")
    print(f"held out (eval qnums, never requested): {len(held_out)} {' '.join(held_out)}")
    print(f"already saved (skipped): {already_saved}")
    print(f"skipped by robots: {skipped_robots}")
    print(f"answer pages requested this run: {len(batch)} (max {args.max})")
    print(f"saved: {downloaded}")
    print(f"failed: {len(failed)} {' '.join(failed)}")
    print(f"not reached this run: {len(todo) - len(batch)}")
    print(f"requests made (index + topics + answers): {fetcher.requests_made}")
    if len(todo) > len(batch):
        print("run fetch_helpcentre.py again to continue")


if __name__ == "__main__":
    main()
