"""Turn raw HTML and PDF files into Markdown plus metadata."""

import hashlib
import importlib.util
import json
import re
import sys
from collections import Counter
from pathlib import Path
from types import ModuleType
from urllib.parse import urlsplit

import pymupdf
import trafilatura
from bs4 import BeautifulSoup, NavigableString

PIPELINE_DIR = Path(__file__).resolve().parent
ROOT = PIPELINE_DIR.parent
RAW_DIR = ROOT / "data" / "raw"
CLEAN_DIR = ROOT / "data" / "clean"

TITLE_SUFFIX = " - Canada.ca"
CHROME_TAGS = ("nav", "footer", "header", "script", "style", "noscript")
CHROME_ROLES = ("navigation", "banner", "contentinfo")
CHROME_IDS = ("wb-bnr", "wb-sm", "wb-info", "gc-info")
HEADING_TAGS = ("h1", "h2", "h3", "h4", "h5", "h6")
# Expandable boxes (<details><summary>) sit under a page heading, e.g. "Principal applicant requirements" under
# one eligibility branch. trafilatura writes every summary as an H2, which loses that nesting, so each summary
# becomes a heading one level below the nearest heading before it (outside any box). None before it: H2.
SUMMARY_DEFAULT_LEVEL = 2
MAX_HEADING_LEVEL = 6
TABLE_BLOCK_OVERLAP = 0.5
META_KEYS = ("url", "fetched_at", "sha256")
# Clean stem = <slug cut to MAX_SLUG_LENGTH>-<sha256 of the raw bytes, first 8>. A fixed cut, so
# doc_ids are the same in every checkout. 176 is the cut corpus v2 got in the main checkout, so
# existing doc_ids and chunk_ids (and the judgments cached under them) keep their keys.
MAX_SLUG_LENGTH = 176
HASH_PREFIX_LENGTH = 8
# A PDF with no title metadata: the first line on its first page with at least this many
# letters (skips stray marks like "`" or a page number), cut to MAX_PDF_TITLE_LENGTH; else
# the PDF's file name from its URL.
PDF_TITLE_PAGES = 1
PDF_TITLE_MIN_LETTERS = 3
MAX_PDF_TITLE_LENGTH = 150
CLEAN_PATTERNS = ("*.md", "*.json")
NUL_CHAR = "\x00"
ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
DATE_MODIFIED_ID = "date-modified"  # newer canada.ca template: <div id="date-modified">
# IRCC HelpCentre answers (pipeline/fetch_helpcentre.py). Title = the question (<h1>); body = the
# answer text after it, cut where the page details start, closing "See also" link lists dropped
# (the same extract_answer the eval uses for official answers); links keep their text only, like
# the other HTML pages. Bytes are decoded as UTF-8: the HTTP header wrongly says ISO-8859-1.
HELPCENTRE_DOC_TYPE = "helpcentre_qa"
HELPCENTRE_META_KEYS = ("qnum", "category")
HELPCENTRE_SLUG_PREFIX = "english-helpcentre-answer-qnum-"  # + qnum; the URL path is the same for all


def load_sibling(name: str) -> ModuleType:
    """Load pipeline/<name>.py by path, as chunk.py and sitemap_check.py do."""
    spec = importlib.util.spec_from_file_location(f"pipeline_{name}", PIPELINE_DIR / f"{name}.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {PIPELINE_DIR / f'{name}.py'}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


helpcentre = load_sibling("fetch_helpcentre")  # the one answer-page check and answer extraction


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


def short_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:HASH_PREFIX_LENGTH]


def clean_stem(url: str, digest: str, seen_stems: set[str], slug: str | None = None) -> tuple[str, list[str]]:
    """<slug cut to MAX_SLUG_LENGTH>-<hash8 of the raw bytes>. If an earlier URL already took
    that stem (same cut slug and same bytes), -<hash8 of the URL> is added; URLs are unique
    after latest_per_url, so that suffix is too. Returns the stem and notes for the counts.
    slug: given for HelpCentre answers (all share one URL path); else built from the URL."""
    slug = slug or slug_from_url(url)
    notes = ["slug_cut"] if len(slug) > MAX_SLUG_LENGTH else []
    stem = f"{slug[:MAX_SLUG_LENGTH]}-{digest[:HASH_PREFIX_LENGTH]}"
    if stem.lower() in seen_stems:  # lower: NTFS names are case-insensitive
        stem = f"{stem}-{short_hash(url)}"
        notes.append("slug_duplicate")
    if stem.lower() in seen_stems:
        raise ValueError(f"clean stem {stem} is already taken (same URL hash prefix)")
    return stem, notes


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


def _outside_box_heading(tag) -> bool:
    return tag.name in HEADING_TAGS and tag.find_parent("details") is None


def summaries_to_headings(soup: BeautifulSoup) -> int:
    """Turn each <summary> into a heading one level below the nearest heading before it that is not inside a
    box (see SUMMARY_DEFAULT_LEVEL). Returns how many were turned."""
    summaries = soup.find_all("summary")
    for summary in summaries:
        previous = summary.find_previous(_outside_box_heading)
        level = min(int(previous.name[1]) + 1, MAX_HEADING_LEVEL) if previous else SUMMARY_DEFAULT_LEVEL
        summary.name = f"h{level}"
    return len(summaries)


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
    summaries_to_headings(soup)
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


def parse_helpcentre(body: bytes, url: str, sidecar: dict) -> tuple[str, dict]:
    """A HelpCentre answer page: the question as title, the answer as one paragraph per block."""
    missing = [key for key in HELPCENTRE_META_KEYS if not sidecar.get(key)]
    if missing:
        raise ValueError(f"{HELPCENTRE_DOC_TYPE} sidecar for {url} missing {', '.join(missing)}")
    # Same check as the fetcher: strict UTF-8, answer block, question <h1>; fails otherwise.
    soup, main, heading, question = helpcentre.answer_page(body, url)
    last_modified = page_date(soup)  # before extract_answer, which edits <main>
    answer = helpcentre.extract_answer(main, heading)
    paragraphs = [line for line in answer.splitlines() if line.strip()]
    if not paragraphs:
        raise ValueError(f"no answer text in {url}")
    fields = {
        "url": url,
        "title": question,
        "program": None,  # dcterms:subject on these pages is the same long topic list everywhere
        "last_modified": last_modified,
        "doc_type": HELPCENTRE_DOC_TYPE,
        "category": sidecar["category"],
        "qnum": str(sidecar["qnum"]),
    }
    return "\n\n".join(paragraphs) + "\n", fields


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


def first_text_line(document) -> str | None:
    for page_number in range(min(PDF_TITLE_PAGES, document.page_count)):
        for line in document[page_number].get_text("text").splitlines():
            line = " ".join(line.split())
            if sum(char.isalpha() for char in line) >= PDF_TITLE_MIN_LETTERS:
                return line[:MAX_PDF_TITLE_LENGTH].strip()
    return None


def url_file_name(url: str) -> str:
    name = Path(urlsplit(url).path).stem.strip()
    if not name:
        raise ValueError(f"no file name in {url}")
    return name


def pdf_title(document, url: str) -> tuple[str, str]:
    """Title metadata, else the first text line, else the file name. Returns (title, source)."""
    title = ((document.metadata or {}).get("title") or "").strip()
    if title:
        return title, "metadata"
    title = first_text_line(document)
    if title:
        return title, "pdf_title_from_text"
    return url_file_name(url), "pdf_title_from_filename"


def parse_pdf(path: Path, url: str) -> tuple[str, dict, str]:
    document = pymupdf.open(path)
    try:
        if document.page_count == 0:
            raise ValueError(f"PDF has no pages: {path.name}")
        info = document.metadata or {}
        title, title_source = pdf_title(document, url)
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
    return markdown.strip() + "\n", fields, title_source


def write_clean(path: Path, seen_stems: set[str]) -> list[str]:
    """Parse one raw file into data/clean. Returns notes (slug cut, title fallback) to count."""
    body = path.read_bytes()
    sidecar = load_sidecar(path, body)
    url = sidecar["url"]
    notes: list[str] = []
    slug = None
    if sidecar.get("doc_type") == HELPCENTRE_DOC_TYPE:
        if path.suffix.lower() != ".html":
            raise ValueError(f"{HELPCENTRE_DOC_TYPE} raw file must be .html: {path.name}")
        markdown, fields = parse_helpcentre(body, url, sidecar)
        slug = f"{HELPCENTRE_SLUG_PREFIX}{fields['qnum']}"
        notes.append(HELPCENTRE_DOC_TYPE)
    elif sidecar.get("doc_type") is not None:
        raise ValueError(f"unknown doc_type {sidecar['doc_type']!r} in {path.with_suffix('.json').name}")
    elif path.suffix.lower() == ".html":
        markdown, fields = parse_html(body, url)
    elif path.suffix.lower() == ".pdf":
        markdown, fields, title_source = parse_pdf(path, url)
        if title_source != "metadata":
            notes.append(title_source)
    else:
        raise ValueError(f"unsupported file {path.name}")
    # PyMuPDF can return NUL characters (e.g. from form fields); PostgreSQL rejects them.
    markdown = markdown.replace(NUL_CHAR, "")
    fields = {
        key: value.replace(NUL_CHAR, "") if isinstance(value, str) else value
        for key, value in fields.items()
    }
    slug, slug_notes = clean_stem(url, sidecar["sha256"], seen_stems, slug)
    seen_stems.add(slug.lower())
    (CLEAN_DIR / f"{slug}.md").write_text(markdown, encoding="utf-8")
    (CLEAN_DIR / f"{slug}.json").write_text(
        json.dumps(fields, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return notes + slug_notes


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
    seen_stems: set[str] = set()
    notes: Counter[str] = Counter()
    parsed = 0
    failed = 0
    for path in documents:
        try:
            notes.update(write_clean(path, seen_stems))
        except Exception as exc:
            failed += 1
            print(f"failed: {path.name}: {type(exc).__name__}: {exc}", file=sys.stderr)
        else:
            parsed += 1
    print(f"parsed: {parsed}")
    print(f"failed: {failed}")
    print(f"slugs cut to {MAX_SLUG_LENGTH} chars: {notes['slug_cut']}")
    print(f"duplicate stems given a URL hash: {notes['slug_duplicate']}")
    print(f"PDF titles from first text line: {notes['pdf_title_from_text']}")
    print(f"PDF titles from file name: {notes['pdf_title_from_filename']}")
    print(f"HelpCentre answers ({HELPCENTRE_DOC_TYPE}): {notes[HELPCENTRE_DOC_TYPE]}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
