"""Turn raw HTML and PDF files into Markdown plus metadata."""

import hashlib
import json
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

import pymupdf
import trafilatura
from bs4 import BeautifulSoup, NavigableString

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
CLEAN_DIR = Path(__file__).resolve().parents[1] / "data" / "clean"

TITLE_SUFFIX = " - Canada.ca"
CHROME_TAGS = ("nav", "footer", "header", "script", "style", "noscript")
CHROME_ROLES = ("navigation", "banner", "contentinfo")
CHROME_IDS = ("wb-bnr", "wb-sm", "wb-info", "gc-info")
HEADING_TAGS = ("h1", "h2", "h3", "h4", "h5", "h6")
TABLE_BLOCK_OVERLAP = 0.5
META_KEYS = ("url", "fetched_at", "sha256")
MAX_CLEAN_PATH_LENGTH = 240
HASH_PREFIX_LENGTH = 8
CLEAN_PATTERNS = ("*.md", "*.json")
NUL_CHAR = "\x00"
ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
DATE_MODIFIED_ID = "date-modified"  # newer canada.ca template: <div id="date-modified">


def raw_documents() -> list[Path]:
    documents = sorted(RAW_DIR.glob("*.html")) + sorted(RAW_DIR.glob("*.pdf"))
    if not documents:
        raise FileNotFoundError(f"no HTML or PDF files in {RAW_DIR}")
    return documents


def load_sidecar(path: Path, body: bytes) -> dict:
    sidecar = path.with_suffix(".json")
    if not sidecar.is_file():
        raise FileNotFoundError(f"missing sidecar for {path.name}")
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    missing = [key for key in META_KEYS if not meta.get(key)]
    if missing:
        raise ValueError(f"{sidecar.name} missing {', '.join(missing)}")
    digest = hashlib.sha256(body).hexdigest()
    if digest != meta["sha256"]:
        raise ValueError(f"sha256 mismatch for {path.name}")
    return meta


def slug_from_url(url: str) -> str:
    path = urlsplit(url).path
    for suffix in (".html", ".htm", ".pdf"):
        if path.lower().endswith(suffix):
            path = path[: -len(suffix)]
            break
    slug = path.strip("/").replace("/", "-")
    if not slug:
        raise ValueError(f"cannot build a slug from {url}")
    return slug


def clean_stem(url: str, digest: str, seen_slugs: set[str]) -> str:
    slug = slug_from_url(url)
    hash_len = HASH_PREFIX_LENGTH
    while True:
        suffix = f"-{digest[:hash_len]}"
        budget = MAX_CLEAN_PATH_LENGTH - len(str(CLEAN_DIR)) - len(suffix) - len(".md") - 2
        if budget < 1:
            raise RuntimeError(f"clean directory path is too long: {CLEAN_DIR}")
        stem = f"{slug[:budget]}{suffix}"
        if stem not in seen_slugs:
            return stem
        if hash_len >= len(digest):
            hash_len += 1
            digest = f"{digest}{hash_len}"
            continue
        hash_len += 1


def meta_content(soup: BeautifulSoup, name: str) -> str | None:
    tag = soup.find("meta", attrs={"name": name})
    if tag is None:
        return None
    value = (tag.get("content") or "").strip()
    return value or None


def element_text(tag) -> str | None:
    return tag.get_text(" ", strip=True) if tag is not None else None


def page_date(soup: BeautifulSoup) -> str | None:
    """The page's "Date modified". canada.ca templates put it in one of three places."""
    candidates = (
        meta_content(soup, "dcterms.modified"),
        element_text(soup.find("time", attrs={"property": "dateModified"})),
        element_text(soup.find(id=DATE_MODIFIED_ID)),
    )
    for candidate in candidates:
        match = ISO_DATE_RE.search(candidate or "")
        if match:
            return match.group(0)
    return None


def html_fields(soup: BeautifulSoup, url: str) -> dict:
    title = meta_content(soup, "dcterms.title")
    if not title:
        title_tag = soup.find("title")
        title = title_tag.get_text(" ", strip=True) if title_tag else ""
        if title.endswith(TITLE_SUFFIX):
            title = title[: -len(TITLE_SUFFIX)].strip()
    if not title:
        raise ValueError(f"no title for {url}")
    return {
        "url": url,
        "title": title,
        "program": meta_content(soup, "dcterms.subject"),
        "last_modified": page_date(soup),
    }


def strip_chrome(soup: BeautifulSoup) -> None:
    for tag in soup.find_all(CHROME_TAGS):
        tag.decompose()
    for role in CHROME_ROLES:
        for tag in soup.find_all(attrs={"role": role}):
            tag.decompose()
    for element_id in CHROME_IDS:
        for tag in soup.find_all(id=element_id):
            tag.decompose()


def table_to_markdown(table) -> str:
    rows = []
    for tr in table.find_all("tr"):
        cells = [
            cell.get_text(" ", strip=True).replace("|", "\\|")
            for cell in tr.find_all(["th", "td"])
        ]
        if cells:
            rows.append(cells)
    if not rows:
        return ""
    width = max(len(row) for row in rows)
    padded = [row + [""] * (width - len(row)) for row in rows]
    header = padded[0]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for row in padded[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def render(node) -> str:
    if isinstance(node, NavigableString):
        text = " ".join(str(node).split())
        return f"{text}\n\n" if text else ""
    name = getattr(node, "name", None)
    if not name or name in CHROME_TAGS:
        return ""
    if name in HEADING_TAGS:
        text = node.get_text(" ", strip=True)
        if not text:
            return ""
        return f"{'#' * int(name[1])} {text}\n\n"
    if name == "table":
        rendered = table_to_markdown(node)
        return f"{rendered}\n\n" if rendered else ""
    if name == "p":
        text = node.get_text(" ", strip=True)
        return f"{text}\n\n" if text else ""
    if name == "li":
        text = node.get_text(" ", strip=True)
        return f"- {text}\n" if text else ""
    if name in ("ul", "ol"):
        items = "".join(render(child) for child in node.find_all("li", recursive=False))
        return f"{items}\n" if items else ""
    return "".join(render(child) for child in node.children)


def html_to_markdown(soup: BeautifulSoup) -> str:
    root = soup.find("main") or soup.body
    if root is None:
        raise ValueError("HTML has no body")
    return render(root).strip()


def parse_html(body: bytes, url: str) -> tuple[str, dict]:
    soup = BeautifulSoup(body, "html.parser")
    fields = html_fields(soup, url)
    strip_chrome(soup)
    markdown = trafilatura.extract(
        str(soup),
        url=url,
        output_format="markdown",
        include_tables=True,
        include_formatting=True,
        include_links=False,
        include_comments=False,
    )
    if markdown is None or not markdown.strip():
        markdown = html_to_markdown(soup)
    if not markdown or not markdown.strip():
        raise ValueError(f"no content extracted from {url}")
    return markdown.strip() + "\n", fields


def pdf_date(value: str | None) -> str | None:
    if not value:
        return None
    raw = value.strip()
    if raw.startswith("D:"):
        raw = raw[2:]
    if len(raw) >= 8 and raw[:8].isdigit():
        return f"{raw[:4]}-{raw[4:6]}-{raw[6:8]}"
    return raw or None


def block_text(block: dict) -> str:
    lines = []
    for line in block.get("lines", []):
        text = "".join(span.get("text", "") for span in line.get("spans", [])).strip()
        if text:
            lines.append(text)
    return "\n".join(lines)


def block_inside_table(bbox, table_rects: list[pymupdf.Rect]) -> bool:
    block = pymupdf.Rect(bbox)
    area = block.get_area()
    if area == 0:
        return False
    for rect in table_rects:
        if (block & rect).get_area() / area >= TABLE_BLOCK_OVERLAP:
            return True
    return False


def page_to_markdown(page) -> str:
    items: list[tuple[float, str]] = []
    table_rects: list[pymupdf.Rect] = []
    for table in page.find_tables(use_layout=False).tables:
        rendered = table.to_markdown().strip()
        if not rendered:
            continue
        items.append((table.bbox[1], rendered))
        table_rects.append(pymupdf.Rect(table.bbox))
    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0 or block_inside_table(block["bbox"], table_rects):
            continue
        text = block_text(block)
        if text:
            items.append((block["bbox"][1], text))
    items.sort(key=lambda item: item[0])
    return "\n\n".join(text for _, text in items)


def parse_pdf(path: Path, url: str) -> tuple[str, dict]:
    document = pymupdf.open(path)
    try:
        if document.page_count == 0:
            raise ValueError(f"PDF has no pages: {path.name}")
        info = document.metadata or {}
        title = (info.get("title") or "").strip()
        if not title:
            raise ValueError(f"no title metadata in {path.name}")
        pages = [page_to_markdown(page).strip() for page in document]
        # TODO: PDF heading levels are not inferred from font size.
        fields = {
            "url": url,
            "title": title,
            "program": None,
            "last_modified": pdf_date(info.get("modDate")),
        }
    finally:
        document.close()
    markdown = "\n\n".join(page for page in pages if page)
    if not markdown.strip():
        raise ValueError(f"no content extracted from {url}")
    return markdown.strip() + "\n", fields


def write_clean(path: Path, seen_slugs: set[str]) -> None:
    body = path.read_bytes()
    sidecar = load_sidecar(path, body)
    url = sidecar["url"]
    if path.suffix.lower() == ".html":
        markdown, fields = parse_html(body, url)
    elif path.suffix.lower() == ".pdf":
        markdown, fields = parse_pdf(path, url)
    else:
        raise ValueError(f"unsupported file {path.name}")
    # PyMuPDF can return NUL characters (e.g. from form fields); PostgreSQL rejects them.
    markdown = markdown.replace(NUL_CHAR, "")
    fields = {
        key: value.replace(NUL_CHAR, "") if isinstance(value, str) else value
        for key, value in fields.items()
    }
    slug = clean_stem(url, sidecar["sha256"], seen_slugs)
    seen_slugs.add(slug)
    (CLEAN_DIR / f"{slug}.md").write_text(markdown, encoding="utf-8")
    (CLEAN_DIR / f"{slug}.json").write_text(
        json.dumps(fields, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def clear_clean_dir() -> int:
    """Delete old clean output so files from earlier runs cannot survive."""
    removed = 0
    for pattern in CLEAN_PATTERNS:
        for path in CLEAN_DIR.glob(pattern):
            path.unlink()
            removed += 1
    return removed


def latest_per_url(documents: list[Path]) -> tuple[list[Path], int]:
    """Keep only the newest fetch of each URL; raw files without a readable sidecar stay
    in the list so write_clean reports them as failures."""
    newest: dict[str, tuple[str, Path]] = {}
    unreadable: list[Path] = []
    for path in documents:
        sidecar = path.with_suffix(".json")
        if not sidecar.is_file():
            unreadable.append(path)
            continue
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
        url, fetched_at = meta.get("url"), meta.get("fetched_at")
        if not url or not fetched_at:
            unreadable.append(path)
            continue
        if url not in newest or fetched_at > newest[url][0]:
            newest[url] = (fetched_at, path)
    kept = sorted(path for _, path in newest.values()) + unreadable
    return kept, len(documents) - len(kept)


def main() -> None:
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    print(f"old clean files removed: {clear_clean_dir()}")
    documents, older_duplicates = latest_per_url(raw_documents())
    print(f"older duplicate fetches skipped: {older_duplicates}")
    seen_slugs: set[str] = set()
    parsed = 0
    failed = 0
    for path in documents:
        try:
            write_clean(path, seen_slugs)
        except Exception as exc:
            failed += 1
            print(f"failed: {path.name}: {type(exc).__name__}: {exc}", file=sys.stderr)
        else:
            parsed += 1
    print(f"parsed: {parsed}")
    print(f"failed: {failed}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
