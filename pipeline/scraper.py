"""BFS crawl of IRCC HTML pages. Save raw HTML and meta JSON."""

import argparse
import hashlib
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlsplit, urlunsplit

import scrapy
from bs4 import BeautifulSoup
from protego import Protego
from scrapy.crawler import CrawlerProcess
from scrapy.exceptions import CloseSpider

SEED_URLS = (
    "https://www.canada.ca/en/immigration-refugees-citizenship.html",
    "https://www.canada.ca/en/immigration-refugees-citizenship/services/immigrate-canada.html",
    "https://www.canada.ca/en/immigration-refugees-citizenship/services/study-canada.html",
    "https://www.canada.ca/en/immigration-refugees-citizenship/services/work-canada.html",
    "https://www.canada.ca/en/immigration-refugees-citizenship/services/visit-canada.html",
    "https://www.canada.ca/en/immigration-refugees-citizenship/services/canadian-citizenship.html",
    "https://www.canada.ca/en/immigration-refugees-citizenship/services/refugees.html",
)
ROBOTS_URL = "https://www.canada.ca/robots.txt"
ALLOWED_HOSTS = frozenset({"www.canada.ca", "canada.ca"})
ALLOWED_PATH_PREFIX = "/en/immigration-refugees-citizenship/"
SECTION_INDEX_PATH = "/en/immigration-refugees-citizenship.html"
USER_AGENT = (
    "IRCC-RAG-bot/1.0 (research crawl; respects robots.txt; "
    "+https://www.canada.ca/en/immigration-refugees-citizenship/services.html)"
)
DOWNLOAD_DELAY_SECONDS = 1
CONCURRENT_REQUESTS = 1
FETCH_TIMEOUT_SECONDS = 60
DEPTH_PRIORITY_BFS = 1
HTML_SUFFIXES = (".html", ".htm")

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def canonicalize(url: str) -> str:
    parts = urlsplit(url)
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path or "/", "", ""))


def is_html_path(path: str) -> bool:
    last = path.rsplit("/", 1)[-1]
    if "." not in last:
        return True
    return last.lower().endswith(HTML_SUFFIXES)


def in_ircc_scope(url: str) -> bool:
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https"):
        return False
    if parts.netloc.lower() not in ALLOWED_HOSTS:
        return False
    if parts.path != SECTION_INDEX_PATH and not parts.path.startswith(ALLOWED_PATH_PREFIX):
        return False
    return is_html_path(parts.path)


def load_robots() -> Protego:
    request = urllib.request.Request(ROBOTS_URL, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=FETCH_TIMEOUT_SECONDS) as response:
            if response.status != 200:
                raise RuntimeError(f"robots.txt returned status {response.status}")
            text = response.read().decode("utf-8")
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(f"failed to read {ROBOTS_URL}") from exc
    if "Disallow:" not in text:
        raise RuntimeError(f"{ROBOTS_URL} contained no Disallow rules")
    return Protego.parse(text)


def body_text(html: bytes) -> str:
    soup = BeautifulSoup(html, "html.parser")
    if soup.body is None:
        return ""
    return soup.body.get_text(" ", strip=True)


def section_index_url(url: str) -> str | None:
    parts = urlsplit(canonicalize(url))
    if not parts.path.lower().endswith(HTML_SUFFIXES):
        return None
    parent = parts.path.rsplit("/", 1)[0]
    if not parent:
        return None
    index_path = f"{parent}.html"
    if index_path == parts.path:
        return None
    return urlunsplit((parts.scheme, parts.netloc, index_path, "", ""))


def meta_nofollow(html: bytes) -> bool:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.find_all("meta"):
        if (tag.get("name") or "").lower() != "robots":
            continue
        tokens = [part.strip().lower() for part in (tag.get("content") or "").split(",")]
        if "nofollow" in tokens:
            return True
    return False


def extract_links(html: bytes, base_url: str) -> list[str]:
    soup = BeautifulSoup(html, "html.parser")
    links: list[str] = []
    seen: set[str] = set()
    for tag in soup.find_all("a", href=True):
        rel = tag.get("rel") or []
        if isinstance(rel, str):
            rel = [rel]
        if any(part.lower() == "nofollow" for part in rel):
            continue
        href = tag["href"].strip()
        if not href or href.startswith(("#", "mailto:", "tel:", "javascript:")):
            continue
        canonical = canonicalize(urljoin(base_url, href))
        if canonical in seen:
            continue
        seen.add(canonical)
        links.append(canonical)
    return links


def save_raw(url: str, body: bytes, fetched_at: str) -> str:
    digest = hashlib.sha256(body).hexdigest()
    (RAW_DIR / f"{digest}.html").write_bytes(body)
    meta = {"url": url, "fetched_at": fetched_at, "sha256": digest}
    (RAW_DIR / f"{digest}.json").write_text(json.dumps(meta) + "\n", encoding="utf-8")
    return digest


def crawler_settings() -> dict:
    return {
        "USER_AGENT": USER_AGENT,
        "ROBOTSTXT_OBEY": True,
        "DOWNLOAD_DELAY": DOWNLOAD_DELAY_SECONDS,
        "DOWNLOAD_DELAY_JITTER": 0,
        "CONCURRENT_REQUESTS": CONCURRENT_REQUESTS,
        "CONCURRENT_REQUESTS_PER_DOMAIN": CONCURRENT_REQUESTS,
        "DOWNLOAD_TIMEOUT": FETCH_TIMEOUT_SECONDS,
        "DEPTH_PRIORITY": DEPTH_PRIORITY_BFS,
        "SCHEDULER_DISK_QUEUE": "scrapy.squeues.PickleFifoDiskQueue",
        "SCHEDULER_MEMORY_QUEUE": "scrapy.squeues.FifoMemoryQueue",
        "TELNETCONSOLE_ENABLED": False,
        "LOG_LEVEL": "INFO",
        "COOKIES_ENABLED": False,
    }


class IrccSpider(scrapy.Spider):
    name = "ircc"
    allowed_domains = ["canada.ca"]
    start_urls = list(SEED_URLS)
    handle_httpstatus_all = True

    def __init__(self, robots: Protego, max_pages: int | None = None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_pages = max_pages
        self.robots = robots
        self.pages_fetched = 0
        self.links_followed = 0

    def at_page_limit(self) -> bool:
        return self.max_pages is not None and self.pages_fetched >= self.max_pages

    def parse(self, response):
        if self.at_page_limit():
            raise CloseSpider(f"max pages {self.max_pages}")
        if response.status != 200:
            raise RuntimeError(f"bad status {response.status} for {response.url}")
        content_type = response.headers.get(b"Content-Type", b"").decode("latin-1").lower()
        if not content_type.startswith("text/html"):
            raise RuntimeError(f"not HTML ({content_type}) for {response.url}")
        page_url = canonicalize(response.url)
        if not in_ircc_scope(page_url):
            raise RuntimeError(f"response left IRCC scope: {response.url}")

        in_scope_links = []
        if not meta_nofollow(response.body):
            for url in extract_links(response.body, response.url):
                if not in_ircc_scope(url):
                    continue
                if not self.robots.can_fetch(url, USER_AGENT):
                    self.logger.info("skipped disallowed %s", url)
                    continue
                in_scope_links.append(url)
        elif not body_text(response.body):
            self.logger.info("meta robots nofollow on empty document %s", response.url)

        if not body_text(response.body) and not in_scope_links:
            index_url = section_index_url(response.url)
            if (
                index_url
                and in_ircc_scope(index_url)
                and self.robots.can_fetch(index_url, USER_AGENT)
            ):
                self.logger.error(
                    "empty document %s; continuing at section index %s",
                    response.url,
                    index_url,
                )
                self.links_followed += 1
                yield scrapy.Request(index_url, callback=self.parse)
                return
            raise RuntimeError(f"no content and no in-scope links for {response.url}")

        fetched_at = datetime.now(timezone.utc).isoformat()
        digest = save_raw(response.url, response.body, fetched_at)
        self.pages_fetched += 1
        self.logger.info("pages fetched: %s saved %s", self.pages_fetched, digest)

        if self.at_page_limit():
            raise CloseSpider(f"max pages {self.max_pages}")

        for url in in_scope_links:
            self.links_followed += 1
            yield scrapy.Request(url, callback=self.parse)

    def closed(self, reason):
        print(f"pages fetched: {self.pages_fetched}")
        print(f"links followed: {self.links_followed}")
        print(f"crawl finished: {reason}")


def main() -> None:
    parser = argparse.ArgumentParser(description="BFS crawl IRCC HTML into data/raw/")
    parser.add_argument("--max-pages", type=int)
    args = parser.parse_args()
    if args.max_pages is not None and args.max_pages < 1:
        raise ValueError("--max-pages must be >= 1")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    robots = load_robots()
    for seed_url in SEED_URLS:
        if not robots.can_fetch(seed_url, USER_AGENT):
            raise RuntimeError(f"robots.txt disallows seed {seed_url}")

    process = CrawlerProcess(crawler_settings())
    process.crawl(IrccSpider, max_pages=args.max_pages, robots=robots)
    process.start()


if __name__ == "__main__":
    main()
