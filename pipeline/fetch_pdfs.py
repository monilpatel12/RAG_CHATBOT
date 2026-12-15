"""Find IRCC PDF links in already-saved raw HTML and download them into data/raw/."""

import argparse
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlsplit, urlunsplit

import requests
from bs4 import BeautifulSoup
from protego import Protego

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
ROBOTS_URL = "https://www.canada.ca/robots.txt"
USER_AGENT = (
    "IRCC-RAG-bot/1.0 (research crawl; respects robots.txt; "
    "+https://www.canada.ca/en/immigration-refugees-citizenship.html)"
)
PDF_HOST = "www.canada.ca"
PDF_PATH_PREFIX = "/content/dam/ircc/"
# English only: IRCC keeps each language in its own folder (english, francais, dari, ...).
ENGLISH_PATH_PART = "/english/"
# PDFs linked only from out-of-scope pages are not fetched (matches chunk.py).
EXCLUDED_PAGE_PREFIXES = ("/en/immigration-refugees-citizenship/corporate/",)
PDF_MAGIC = b"%PDF"
DOWNLOAD_DELAY_SECONDS = 1
REQUEST_TIMEOUT_SECONDS = 60
HASH_PREFIX_LENGTH = 8
MAX_PATH_LENGTH = 240


def canonicalize(url: str) -> str:
    parts = urlsplit(url.strip())
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path, "", ""))


def is_wanted_pdf(url: str) -> bool:
    parts = urlsplit(url)
    path = parts.path.lower()
    return (
        parts.scheme in ("http", "https")
        and parts.netloc == PDF_HOST
        and path.startswith(PDF_PATH_PREFIX)
        and path.endswith(".pdf")
        and ENGLISH_PATH_PART in path
    )


def load_robots() -> Protego:
    response = requests.get(ROBOTS_URL, headers={"User-Agent": USER_AGENT}, timeout=REQUEST_TIMEOUT_SECONDS)
    if response.status_code != 200:
        raise RuntimeError(f"robots.txt returned status {response.status_code}")
    if "Disallow:" not in response.text:
        raise RuntimeError(f"{ROBOTS_URL} contained no Disallow rules")
    return Protego.parse(response.text)


def read_sidecar(path: Path) -> dict:
    sidecar = path.with_suffix(".json")
    if not sidecar.is_file():
        raise FileNotFoundError(f"missing sidecar for {path.name}")
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    if not meta.get("url"):
        raise ValueError(f"{sidecar.name} has no url")
    return meta


def saved_urls() -> set[str]:
    return {canonicalize(str(read_sidecar(path)["url"])) for path in RAW_DIR.glob("*.pdf")}


def pdf_links(html_paths: list[Path]) -> tuple[list[str], int]:
    """PDF URLs linked from in-scope pages, in first-seen order, and the count of pages scanned."""
    found: dict[str, None] = {}
    scanned = 0
    for path in html_paths:
        page_url = str(read_sidecar(path)["url"])
        if urlsplit(page_url).path.startswith(EXCLUDED_PAGE_PREFIXES):
            continue
        scanned += 1
        soup = BeautifulSoup(path.read_bytes(), "html.parser")
        for tag in soup.find_all("a", href=True):
            url = canonicalize(urljoin(page_url, tag["href"]))
            if is_wanted_pdf(url):
                found.setdefault(url, None)
    return list(found), scanned


def slug_from_url(url: str) -> str:
    path = urlsplit(url).path
    if path.lower().endswith(".pdf"):
        path = path[: -len(".pdf")]
    slug = re.sub(r'[<>:"\\|?*]', "-", path.strip("/").replace("/", "-"))
    if not slug:
        raise ValueError(f"cannot build a slug from {url}")
    room = MAX_PATH_LENGTH - len(str(RAW_DIR)) - 1 - (1 + HASH_PREFIX_LENGTH + len(".json"))
    if room < 1:
        raise RuntimeError(f"raw directory path is too long: {RAW_DIR}")
    return slug[:room]


def save_pdf(url: str, body: bytes) -> None:
    digest = hashlib.sha256(body).hexdigest()
    stem = f"{slug_from_url(url)}-{digest[:HASH_PREFIX_LENGTH]}"
    (RAW_DIR / f"{stem}.pdf").write_bytes(body)
    meta = {"url": url, "fetched_at": datetime.now(timezone.utc).isoformat(), "sha256": digest}
    (RAW_DIR / f"{stem}.json").write_text(json.dumps(meta) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download IRCC PDFs linked from saved raw HTML")
    parser.add_argument("--dry-run", action="store_true", help="only count links, download nothing")
    args = parser.parse_args()

    html_paths = sorted(RAW_DIR.glob("*.html"))
    if not html_paths:
        raise FileNotFoundError(f"no HTML files in {RAW_DIR}")
    links, scanned = pdf_links(html_paths)
    robots = load_robots()
    allowed = [url for url in links if robots.can_fetch(url, USER_AGENT)]
    already = saved_urls()
    todo = [url for url in allowed if url not in already]
    print(f"pages scanned: {scanned}")
    print(f"pdf links found: {len(links)}")
    print(f"skipped by robots: {len(links) - len(allowed)}")
    print(f"already saved: {len(allowed) - len(todo)}")
    print(f"to download: {len(todo)}")
    if args.dry_run:
        return

    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    downloaded = 0
    failed = 0
    for url in todo:
        time.sleep(DOWNLOAD_DELAY_SECONDS)
        try:
            response = session.get(url, timeout=REQUEST_TIMEOUT_SECONDS)
        except requests.RequestException as exc:
            failed += 1
            print(f"failed {url}: {exc}")
            continue
        if response.status_code != 200 or not response.content.startswith(PDF_MAGIC):
            failed += 1
            print(f"failed status={response.status_code} bytes={len(response.content)} {url}")
            continue
        save_pdf(url, response.content)
        downloaded += 1
        print(f"downloaded {downloaded} / {len(todo)} {url}")
    print(f"downloaded: {downloaded}")
    print(f"failed: {failed}")


if __name__ == "__main__":
    main()
