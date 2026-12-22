"""Compare the IRCC sitemap with data/raw/; write the to-fetch and removed URL lists.

To fetch: sitemap URLs never saved, and saved URLs whose <lastmod> is newer than their
newest saved fetched_at. URLs robots.txt disallows, and known failures (a failure in
data/failed_urls.txt newer than the URL's <lastmod>), are counted, not listed.
Removed: saved URLs that were in the previous sitemap snapshot (data/sitemap.xml, read
before it is overwritten) and are gone from today's. The list is cumulative: earlier
removed URLs stay until they come back to the sitemap. Saved pages that were never in
the sitemap (noindex pages from the BFS crawl) are counted and kept, not removed.
Everything skips the paths chunk.py excludes and covers English IRCC HTML pages only.
"""

import importlib.util
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType

import requests

PIPELINE_DIR = Path(__file__).resolve().parent
ROOT = PIPELINE_DIR.parent


def load_sibling(name: str) -> ModuleType:
    """Load pipeline/<name>.py by path: "chunk" is also a stdlib module on Python 3.11,
    so a plain import could pick up the wrong one depending on sys.path."""
    spec = importlib.util.spec_from_file_location(f"pipeline_{name}", PIPELINE_DIR / f"{name}.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {PIPELINE_DIR / f'{name}.py'}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


chunk = load_sibling("chunk")  # one source of truth for the scope rule
fetch = load_sibling("fetch_missing")  # same User-Agent, robots, raw and failure records

DATA_DIR = ROOT / "data"
SITEMAP_PATH = DATA_DIR / "sitemap.xml"
MISSING_PATH = DATA_DIR / "missing_urls.txt"
REMOVED_PATH = DATA_DIR / "removed_urls.txt"
SAVED_PATH = DATA_DIR / "saved_urls.txt"
SITEMAP_URL = "https://www.canada.ca/en/immigration-refugees-citizenship.sitemap.xml"
TRACKED_PATH_PART = "/en/immigration-refugees-citizenship/"
TRACKED_SUFFIX = ".html"
SAMPLE_SIZE = 10


def download(url: str) -> bytes:
    response = requests.get(url, headers={"User-Agent": fetch.USER_AGENT}, timeout=fetch.REQUEST_TIMEOUT_SECONDS)
    if response.status_code != 200:
        raise RuntimeError(f"{url} returned status {response.status_code}")
    return response.content


def parse_sitemap(data: bytes) -> dict[str, datetime]:
    """URL -> newest <lastmod>. Follows a sitemap index into its sub-sitemaps."""
    root = ET.fromstring(data)
    tag = root.tag.split("}")[-1]
    entries: dict[str, datetime] = {}
    if tag == "sitemapindex":
        for element in root:
            loc = element.find("{*}loc")
            if loc is None or not loc.text:
                raise ValueError("sitemap index entry has no <loc>")
            print(f"sub-sitemap: {loc.text.strip()}")
            time.sleep(fetch.DOWNLOAD_DELAY_SECONDS)
            for url, lastmod in parse_sitemap(download(loc.text.strip())).items():
                entries[url] = max(lastmod, entries.get(url, lastmod))
    elif tag == "urlset":
        for element in root:
            loc = element.find("{*}loc")
            lastmod = element.find("{*}lastmod")
            if loc is None or not loc.text:
                raise ValueError("sitemap entry has no <loc>")
            if lastmod is None or not lastmod.text:
                raise ValueError(f"sitemap entry has no <lastmod>: {loc.text.strip()}")
            url = fetch.canonicalize(loc.text)
            stamp = fetch.parse_time(lastmod.text, url)
            entries[url] = max(stamp, entries.get(url, stamp))
    else:
        raise ValueError(f"unknown sitemap root: {tag}")
    return entries


def is_tracked(url: str) -> bool:
    """English IRCC HTML page that chunk.py keeps."""
    return TRACKED_PATH_PART in url and url.endswith(TRACKED_SUFFIX) and chunk.url_in_scope(url)


def previous_snapshot() -> set[str]:
    """Tracked URLs in the stored sitemap from the last run; empty if there is none."""
    if not SITEMAP_PATH.is_file():
        print(f"previous sitemap: absent ({SITEMAP_PATH.relative_to(ROOT)}), so nothing counts as removed")
        return set()
    urls = {url for url in parse_sitemap(SITEMAP_PATH.read_bytes()) if is_tracked(url)}
    print(f"previous sitemap in scope: {len(urls)}")
    return urls


def read_list(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    lines = path.read_text(encoding="utf-8").splitlines()
    return {line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")}


def write_list(path: Path, urls: list[str], header: str | None = None) -> None:
    lines = ([header] if header else []) + urls
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")


def show_sample(label: str, urls: list[str]) -> None:
    print(f"{label} sample:")
    for url in urls[:SAMPLE_SIZE]:
        print(f"  {url}")


def main() -> None:
    generated_at = datetime.now(timezone.utc)
    previous = previous_snapshot()  # read before today's download overwrites it
    print(f"downloading {SITEMAP_URL}")
    data = download(SITEMAP_URL)
    sitemap = parse_sitemap(data)
    print(f"sitemap unique urls: {len(sitemap)}")
    in_scope = {url: lastmod for url, lastmod in sitemap.items() if is_tracked(url)}
    print(f"skipped as not IRCC EN html or excluded by chunk.py: {len(sitemap) - len(in_scope)}")
    print(f"sitemap in scope: {len(in_scope)}")

    saved = fetch.newest_fetches()
    print(f"saved unique urls: {len(saved)}")
    saved_in_scope = {url for url in saved if is_tracked(url)}
    print(f"saved IRCC EN html in scope: {len(saved_in_scope)}")

    new = [url for url in in_scope if url not in saved]
    stale = [url for url in in_scope if url in saved and in_scope[url] > saved[url]]
    print(f"up to date: {len(in_scope) - len(new) - len(stale)}")
    print(f"new (in sitemap, never saved): {len(new)}")
    print(f"changed (lastmod newer than fetched_at): {len(stale)}")

    failures = fetch.load_failures()
    known_failures = {url for url in new + stale if url in failures and failures[url] > in_scope[url]}
    robots = fetch.load_robots()
    candidates = [url for url in new + stale if url not in known_failures]
    to_fetch = sorted(url for url in candidates if robots.can_fetch(url, fetch.USER_AGENT))
    print(f"known failures (failed after their lastmod, not listed): {len(known_failures)}")
    print(f"skipped by robots: {len(candidates) - len(to_fetch)}")
    print(f"to fetch: {len(to_fetch)}")

    not_in_sitemap = saved_in_scope - set(in_scope)
    earlier_removed = read_list(REMOVED_PATH)
    removed = sorted(not_in_sitemap & (previous | earlier_removed))
    print(f"saved in scope, not in sitemap: {len(not_in_sitemap)}")
    print(f"  removed (in an earlier sitemap, gone now): {len(removed)}")
    print(f"  kept (never in a stored sitemap, e.g. noindex pages): {len(not_in_sitemap) - len(removed)}")

    write_list(MISSING_PATH, to_fetch, f"{fetch.GENERATED_AT_PREFIX}{generated_at.isoformat()}")
    write_list(REMOVED_PATH, removed)
    write_list(SAVED_PATH, sorted(saved))
    SITEMAP_PATH.write_bytes(data)  # last: the old snapshot decides removals until the lists are written
    for path, count in ((SITEMAP_PATH, len(sitemap)), (MISSING_PATH, len(to_fetch)),
                        (REMOVED_PATH, len(removed)), (SAVED_PATH, len(saved))):
        print(f"wrote: {path.relative_to(ROOT)} ({count})")
    show_sample("to fetch", to_fetch)
    show_sample("known failures", sorted(known_failures))
    show_sample("removed", removed)


if __name__ == "__main__":
    main()
