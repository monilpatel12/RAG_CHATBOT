"""Download URLs from data/missing_urls.txt into data/raw/."""

import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import requests
from protego import Protego

MISSING_PATH = Path(__file__).resolve().parents[1] / "data" / "missing_urls.txt"
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
ROBOTS_URL = "https://www.canada.ca/robots.txt"
USER_AGENT = (
    "IRCC-RAG-bot/1.0 (research crawl; respects robots.txt; "
    "+https://www.canada.ca/en/immigration-refugees-citizenship.html)"
)
DOWNLOAD_DELAY_SECONDS = 1
REQUEST_TIMEOUT_SECONDS = 60
MAX_ATTEMPTS = 2
MIN_BODY_BYTES = 1000
HASH_PREFIX_LENGTH = 8
MAX_PATH_LENGTH = 240

TAG_RE = re.compile(r"(?is)<(script|style)\b.*?>.*?</\1>|<[^>]+>")


def canonicalize(url: str) -> str:
    parts = urlsplit(url.strip())
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path, "", ""))


def load_urls() -> list[str]:
    if not MISSING_PATH.is_file():
        raise FileNotFoundError(MISSING_PATH)
    seen: set[str] = set()
    urls: list[str] = []
    for line_number, line in enumerate(MISSING_PATH.read_text(encoding="utf-8").splitlines(), start=1):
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
    if not urls:
        raise ValueError(f"{MISSING_PATH} has no URLs")
    return urls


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


def saved_urls() -> set[str]:
    found: set[str] = set()
    for path in RAW_DIR.glob("*.json"):
        meta = json.loads(path.read_text(encoding="utf-8"))
        url = meta.get("url")
        if not url:
            raise ValueError(f"{path.name} has no url")
        found.add(canonicalize(str(url)))
    return found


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
        if response.status_code == 429 and attempt + 1 < MAX_ATTEMPTS:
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


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    urls = load_urls()
    robots = load_robots()
    already = saved_urls()
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    skipped_robots = 0
    already_saved = 0
    downloaded = 0
    failed = 0
    for url in urls:
        if not robots.can_fetch(url, USER_AGENT):
            skipped_robots += 1
            print(f"robots {url}")
            continue
        if url in already:
            already_saved += 1
            continue
        time.sleep(DOWNLOAD_DELAY_SECONDS)
        try:
            response = download(session, url)
        except requests.RequestException as exc:
            failed += 1
            print(f"failed {url}: {exc}")
            continue
        if response is None or response.status_code != 200:
            status = None if response is None else response.status_code
            failed += 1
            print(f"failed status={status} {url}")
            continue
        body = response.content
        if len(body) <= MIN_BODY_BYTES or not body_has_text(body):
            failed += 1
            print(f"failed bytes={len(body)} {url}")
            continue
        save_page(url, body)
        already.add(url)
        downloaded += 1
        print(f"downloaded {downloaded} {url}")
    print(f"total: {len(urls)}")
    print(f"skipped by robots: {skipped_robots}")
    print(f"already saved: {already_saved}")
    print(f"downloaded: {downloaded}")
    print(f"failed: {failed}")


if __name__ == "__main__":
    main()
