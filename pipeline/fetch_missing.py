"""Download URLs from data/missing_urls.txt (written by sitemap_check.py) into data/raw/.

Stops after MAX_FETCH_PER_RUN requests. The next run continues: URLs saved or failed
after the list's generated_at line are skipped, so a re-run picks up where the last one
stopped (re-running sitemap_check.py also works). Raw files are never deleted; a re-fetched
page gets a new raw file, and parse.py keeps the newest fetch per URL.

Permanent failures (HTTP 4xx other than 429, 5xx after a retry, a body too small or with no
text) are appended to data/failed_urls.txt as "failed_at<TAB>reason<TAB>url"; sitemap_check.py
reports them as known failures instead of to-fetch until the page's <lastmod> changes.
Network errors, timeouts and 429 are not recorded, so the next run retries them.
"""

import argparse
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import requests
from protego import Protego

ROOT = Path(__file__).resolve().parents[1]
MISSING_PATH = ROOT / "data" / "missing_urls.txt"
RAW_DIR = ROOT / "data" / "raw"
FAILED_PATH = ROOT / "data" / "failed_urls.txt"
ROBOTS_URL = "https://www.canada.ca/robots.txt"
USER_AGENT = (
    "IRCC-RAG-bot/1.0 (research crawl; respects robots.txt; "
    "+https://www.canada.ca/en/immigration-refugees-citizenship.html)"
)
DOWNLOAD_DELAY_SECONDS = 1
REQUEST_TIMEOUT_SECONDS = 60
MAX_ATTEMPTS = 2
TOO_MANY_REQUESTS = 429
SERVER_ERROR_MIN = 500
FAILED_FIELDS = 3  # failed_at, reason, url
MIN_BODY_BYTES = 1000
HASH_PREFIX_LENGTH = 8
MAX_PATH_LENGTH = 240
MAX_FETCH_PER_RUN = 1000  # requests per run (successes and failures); the next run continues
GENERATED_AT_PREFIX = "# generated_at "  # first line of missing_urls.txt, from sitemap_check.py

TAG_RE = re.compile(r"(?is)<(script|style)\b.*?>.*?</\1>|<[^>]+>")


def canonicalize(url: str) -> str:
    parts = urlsplit(url.strip())
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path, "", ""))


def parse_time(value: str, where: str) -> datetime:
    parsed = datetime.fromisoformat(value.strip())
    if parsed.tzinfo is None:
        raise ValueError(f"{where}: time has no timezone: {value!r}")
    return parsed


def load_urls() -> tuple[datetime, list[str]]:
    """The list's generated_at time and its URLs (deduplicated, in file order)."""
    if not MISSING_PATH.is_file():
        raise FileNotFoundError(f"{MISSING_PATH} not found; run sitemap_check.py first")
    lines = MISSING_PATH.read_text(encoding="utf-8").splitlines()
    if not lines or not lines[0].startswith(GENERATED_AT_PREFIX):
        raise ValueError(f"{MISSING_PATH.name} has no '{GENERATED_AT_PREFIX.strip()}' line; re-run sitemap_check.py")
    generated_at = parse_time(lines[0][len(GENERATED_AT_PREFIX) :], MISSING_PATH.name)
    seen: set[str] = set()
    urls: list[str] = []
    for line_number, line in enumerate(lines[1:], start=2):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        url = canonicalize(stripped)
        if not url.startswith("http"):
            raise ValueError(f"{MISSING_PATH.name}:{line_number} is not an http URL")
        if url in seen:
            continue
        seen.add(url)
        urls.append(url)
    return generated_at, urls


def load_robots() -> Protego:
    response = requests.get(
        ROBOTS_URL,
        headers={"User-Agent": USER_AGENT},
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    if response.status_code != 200:
        raise RuntimeError(f"robots.txt returned status {response.status_code}")
    if "Disallow:" not in response.text:
        raise RuntimeError(f"{ROBOTS_URL} contained no Disallow rules")
    return Protego.parse(response.text)


def newest_fetches() -> dict[str, datetime]:
    """Saved URL -> newest fetched_at across all raw sidecars."""
    newest: dict[str, datetime] = {}
    sidecars = 0
    for path in RAW_DIR.glob("*.json"):
        meta = json.loads(path.read_text(encoding="utf-8"))
        if not meta.get("url") or not meta.get("fetched_at"):
            raise ValueError(f"{path.name} has no url or fetched_at")
        url = canonicalize(str(meta["url"]))
        fetched = parse_time(str(meta["fetched_at"]), path.name)
        newest[url] = max(fetched, newest.get(url, fetched))
        sidecars += 1
    print(f"raw sidecars: {sidecars}")
    return newest


def load_failures() -> dict[str, datetime]:
    """URL -> newest recorded permanent failure time; an absent file means none."""
    failures: dict[str, datetime] = {}
    if not FAILED_PATH.is_file():
        return failures
    for line_number, line in enumerate(FAILED_PATH.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        fields = line.split("\t")
        if len(fields) != FAILED_FIELDS:
            raise ValueError(f"{FAILED_PATH.name}:{line_number} needs {FAILED_FIELDS} tab-separated fields")
        failed_at = parse_time(fields[0], f"{FAILED_PATH.name}:{line_number}")
        url = canonicalize(fields[2])
        failures[url] = max(failed_at, failures.get(url, failed_at))
    return failures


def record_failure(url: str, reason: str) -> None:
    failed_at = datetime.now(timezone.utc).isoformat()
    with FAILED_PATH.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(f"{failed_at}\t{reason}\t{url}\n")


def slug_from_url(url: str) -> str:
    path = urlsplit(url).path
    for suffix in (".html", ".htm", ".pdf"):
        if path.lower().endswith(suffix):
            path = path[: -len(suffix)]
            break
    slug = path.strip("/").replace("/", "-")
    slug = re.sub(r'[<>:"\\|?*]', "-", slug)
    if not slug:
        raise ValueError(f"cannot build a slug from {url}")
    extra = 1 + HASH_PREFIX_LENGTH + len(".html")
    room = MAX_PATH_LENGTH - len(str(RAW_DIR)) - 1 - extra
    if room < 1:
        raise RuntimeError(f"raw directory path is too long: {RAW_DIR}")
    return slug[:room]


def body_has_text(body: bytes) -> bool:
    text = TAG_RE.sub(" ", body.decode("utf-8", errors="replace"))
    return bool(re.search(r"\w", text))


def download(session: requests.Session, url: str) -> requests.Response | None:
    for attempt in range(MAX_ATTEMPTS):
        try:
            response = session.get(url, timeout=REQUEST_TIMEOUT_SECONDS)
        except requests.Timeout:
            if attempt + 1 < MAX_ATTEMPTS:
                time.sleep(DOWNLOAD_DELAY_SECONDS)
                continue
            return None
        retry = response.status_code == TOO_MANY_REQUESTS or response.status_code >= SERVER_ERROR_MIN
        if retry and attempt + 1 < MAX_ATTEMPTS:
            time.sleep(DOWNLOAD_DELAY_SECONDS)
            continue
        return response
    return None


def save_page(url: str, body: bytes) -> None:
    digest = hashlib.sha256(body).hexdigest()
    stem = f"{slug_from_url(url)}-{digest[:HASH_PREFIX_LENGTH]}"
    (RAW_DIR / f"{stem}.html").write_bytes(body)
    meta = {
        "url": url,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "sha256": digest,
    }
    (RAW_DIR / f"{stem}.json").write_text(json.dumps(meta) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--max",
        type=int,
        default=MAX_FETCH_PER_RUN,
        help=f"most requests this run (default {MAX_FETCH_PER_RUN})",
    )
    args = parser.parse_args()
    if args.max < 1:
        parser.error("--max must be at least 1")
    return args


def fetch_one(session: requests.Session, url: str) -> str | None:
    """Download and save one page. Returns None on success, else the failure reason;
    permanent failures (4xx other than 429, tiny or empty body) are also written to failed_urls.txt."""
    try:
        response = download(session, url)
    except requests.RequestException as exc:
        return f"error {type(exc).__name__}"
    if response is None:
        return "timeout"
    if response.status_code != 200:
        reason = f"status={response.status_code}"
        if response.status_code != TOO_MANY_REQUESTS and response.status_code < SERVER_ERROR_MIN:
            record_failure(url, reason)  # 4xx only: a 5xx may be a short outage, retried next run
        return reason
    body = response.content
    if len(body) <= MIN_BODY_BYTES or not body_has_text(body):
        reason = f"bytes={len(body)}"
        record_failure(url, reason)
        return reason
    save_page(url, body)
    return None


def main() -> None:
    args = parse_args()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    generated_at, urls = load_urls()
    print(f"list: {len(urls)} urls, generated_at {generated_at.isoformat()}")
    if not urls:
        print("nothing to fetch")
        return
    newest = newest_fetches()
    failures = load_failures()
    print(f"recorded failures: {len(failures)}")
    robots = load_robots()
    already_saved = 0
    already_failed = 0
    skipped_robots = 0
    todo: list[str] = []
    for url in urls:  # since the list was written = by an earlier run of this script
        if url in newest and newest[url] >= generated_at:
            already_saved += 1
        elif url in failures and failures[url] >= generated_at:
            already_failed += 1
        elif not robots.can_fetch(url, USER_AGENT):
            skipped_robots += 1
            print(f"robots {url}")
        else:
            todo.append(url)
    batch = todo[: args.max]
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    downloaded = 0
    failed = 0
    for url in batch:
        time.sleep(DOWNLOAD_DELAY_SECONDS)
        reason = fetch_one(session, url)
        if reason is None:
            downloaded += 1
            print(f"downloaded {downloaded} {url}")
        else:
            failed += 1
            print(f"failed {reason} {url}")
    left = len(todo) - len(batch)
    print(f"total in list: {len(urls)}")
    print(f"already saved since the list was written: {already_saved}")
    print(f"already failed since the list was written: {already_failed}")
    print(f"skipped by robots: {skipped_robots}")
    print(f"requests this run: {len(batch)} (max {args.max})")
    print(f"downloaded: {downloaded}")
    print(f"failed: {failed}")
    print(f"not reached this run: {left}")
    if left:
        print("run fetch_missing.py again to continue")


if __name__ == "__main__":
    main()
