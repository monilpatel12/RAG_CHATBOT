"""Parent-child chunks from data/clean markdown."""

import importlib.util
import json
import re
from datetime import date
from pathlib import Path
from types import ModuleType
from urllib.parse import urlsplit

import tiktoken

PIPELINE_DIR = Path(__file__).resolve().parent
ROOT = PIPELINE_DIR.parent
CLEAN_DIR = ROOT / "data" / "clean"
CHUNKS_PATH = ROOT / "data" / "chunks.jsonl"
# Saved URLs no longer in the IRCC sitemap (written by sitemap_check.py); not chunked.
REMOVED_PATH = ROOT / "data" / "removed_urls.txt"
CHUNKS_TMP_PATH = CHUNKS_PATH.with_suffix(".jsonl.tmp")

# Child limits apply to the full embedded text (title + section prefix + body).
# Max is 450 cl100k tokens, not 500: bge's WordPiece tokenizer counts more tokens
# than cl100k, and bge-base truncates at 512, so 500 left ~3% of chunks cut off.
CHILD_MIN_TOKENS = 300
CHILD_MAX_TOKENS = 450
PARENT_MIN_TOKENS = 1200
PARENT_MAX_TOKENS = 1500
BLOCK_SEPARATOR = "\n\n"
# A child cut at an H3 gets "H2 > H3" as its heading line, so two same-named H3s on one page (e.g. "Principal
# applicant requirements" under two eligibility branches) differ in the text that is embedded, indexed and reranked.
# The record's "section" stays the H3 alone (shown in the app's sources).
HEADING_PATH_SEPARATOR = " > "
# URL path prefixes (compared lowercased) that are out of scope.
EXCLUDED_PATH_PREFIXES = (
    # Corporate pages (reports, research, briefing binders) are out of scope for applicants.
    "/en/immigration-refugees-citizenship/corporate/",
    # News releases are point-in-time and never updated; they outranked current rule pages.
    "/en/immigration-refugees-citizenship/news/",
    # Canadian passports, not immigration (pages, then the passport PDFs).
    "/en/immigration-refugees-citizenship/services/canadian-passports/",
    "/content/dam/ircc/migration/ircc/english/passport/",
    "/content/dam/ircc/documents/pdf/english/services/passport/",
)
# Checked first; they win over the exclusions. Travel documents for refugees,
# protected persons and stateless people are in scope.
KEPT_PATH_PREFIXES = (
    "/en/immigration-refugees-citizenship/services/canadian-passports/travel-documents-non-canadians",
    "/en/immigration-refugees-citizenship/services/canadian-passports/fees/travel-document-canada.html",
    "/content/dam/ircc/migration/ircc/english/passport/forms/pdf/pptc190.pdf",
    "/content/dam/ircc/migration/ircc/english/passport/forms/pdf/pptc192.pdf",
)
LAST_MODIFIED_RE = re.compile(r"\d{4}-\d{2}-\d{2}")

_ENCODER = tiktoken.get_encoding("cl100k_base")

# Trafilatura sometimes emits "## ## Heading"; collapse to "## Heading".
REPEATED_HEADING_RE = re.compile(r"^(#{1,6}) +(?:#{1,6} +)+", re.M)
TABLE_SEPARATOR_RE = re.compile(r"^\|(\s*:?-+:?\s*\|)+$")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n")

CATEGORIES = (
    "Permanent Residence",
    "Temporary Residence",
    "Citizenship",
    "Refugees",
    "Programs",
    "Eligibility",
    "Application process",
    "After applying",
    "Policy updates",
    "Help Centre",
    "Guides and forms",
)
STAGES = (
    "Eligibility",
    "Documents",
    "Fees",
    "Application process",
    "Processing times",
    "Check status",
    "After applying",
    "Policy updates",
)
CLEAN_KEYS = ("url", "title", "program", "last_modified")
MISSING_SIDECAR_SAMPLE = 5  # file names shown when clean docs have no sidecar
# Clean docs from IRCC HelpCentre answers (parse.py) carry doc_type, category and qnum in their
# sidecar. One answer is usually one chunk; the question is the title, so it starts every chunk.
HELPCENTRE_DOC_TYPE = "helpcentre_qa"
HELPCENTRE_SIDECAR_KEYS = ("doc_type", "category", "qnum")


def load_sibling(name: str) -> ModuleType:
    """Load pipeline/<name>.py by path (as sitemap_check.py does): this file is also loaded by
    path from sitemap_check.py, so pipeline/ is not always on sys.path."""
    spec = importlib.util.spec_from_file_location(f"pipeline_{name}", PIPELINE_DIR / f"{name}.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {PIPELINE_DIR / f'{name}.py'}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


helpcentre = load_sibling("fetch_helpcentre")  # one source of truth for the eval hold-out qnums


class Block:
    def __init__(self, section: str, parent_section: str, text: str) -> None:
        self.section = section
        self.parent_section = parent_section
        self.text = text.strip()

    def with_text(self, text: str) -> "Block":
        return Block(self.section, self.parent_section, text)


def token_count(text: str) -> int:
    return len(_ENCODER.encode(text))


def normalize(text: str) -> str:
    return re.sub(r"[-_/]+", " ", text).lower()


def normalize_headings(markdown: str) -> str:
    return REPEATED_HEADING_RE.sub(r"\1 ", markdown)


def match_label(text: str, labels: tuple[str, ...]) -> str | None:
    haystack = normalize(text)
    for label in sorted(labels, key=len, reverse=True):
        if normalize(label) in haystack:
            return label
    return None


def is_table(text: str) -> bool:
    return any(line.lstrip().startswith("|") for line in text.splitlines())


def split_by_heading(markdown: str, level: int) -> list[tuple[str | None, str]]:
    pattern = re.compile(rf"^#{{{level}}} (?!#)(.*\S)\s*$", re.M)
    matches = list(pattern.finditer(markdown))
    if not matches:
        body = markdown.strip()
        return [(None, body)] if body else []
    sections: list[tuple[str | None, str]] = []
    preamble = markdown[: matches[0].start()].strip()
    if preamble:
        sections.append((None, preamble))
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(markdown)
        body = markdown[match.start() : end].strip()
        if body:
            sections.append((match.group(1).strip(), body))
    return sections


def join_blocks(blocks: list[Block]) -> str:
    return BLOCK_SEPARATOR.join(block.text for block in blocks).strip()


def with_prefix(title: str, section: str, body: str) -> str:
    return f"{title}\n{section}\n\n{body.strip()}"


def heading_path(block: Block) -> str:
    """The block's heading line: "H2 > H3" when it was cut at an H3, else its section."""
    if block.section == block.parent_section:
        return block.section
    return f"{block.parent_section}{HEADING_PATH_SEPARATOR}{block.section}"


def parent_size(blocks: list[Block]) -> int:
    return token_count(join_blocks(blocks))


def child_sizer(title: str):
    def size(blocks: list[Block]) -> int:
        return token_count(with_prefix(title, heading_path(blocks[0]), join_blocks(blocks)))

    return size


def split_each(blocks: list[Block], size, maximum: int) -> list[Block]:
    pieces: list[Block] = []
    for block in blocks:
        if block.text:
            pieces.extend(split_large(block, size, maximum))
    return pieces


def hard_split(block: Block, size, maximum: int) -> list[Block]:
    overhead = size([block.with_text("")])
    budget = maximum - overhead
    if budget < 1:
        raise ValueError(f"title and section alone exceed {maximum} tokens: {block.section!r}")
    tokens = _ENCODER.encode(block.text)
    pieces: list[Block] = []
    start = 0
    while start < len(tokens):
        end = min(len(tokens), start + budget)
        piece = block.with_text(_ENCODER.decode(tokens[start:end]))
        # Decoded slices can re-encode to a few more tokens, so shrink until it fits.
        while size([piece]) > maximum and end - start > 1:
            end -= 1
            piece = block.with_text(_ENCODER.decode(tokens[start:end]))
        if size([piece]) > maximum:
            raise ValueError(f"cannot fit text into {maximum} tokens: {block.section!r}")
        if piece.text:
            pieces.append(piece)
        start = end
    return pieces


def split_sentences(block: Block, size, maximum: int) -> list[Block]:
    sentences = [part for part in SENTENCE_SPLIT_RE.split(block.text) if part.strip()]
    if len(sentences) > 1:
        return split_each([block.with_text(sentence) for sentence in sentences], size, maximum)
    return hard_split(block, size, maximum)


def split_table(block: Block, size, maximum: int) -> list[Block]:
    """Split a table by rows; every piece repeats the header row."""
    lines = [line.strip() for line in block.text.splitlines() if line.strip()]
    header_len = 2 if len(lines) > 1 and TABLE_SEPARATOR_RE.match(lines[1]) else 1
    header, rows = lines[:header_len], lines[header_len:]
    if not rows:
        return split_sentences(block, size, maximum)

    def table_block(table_rows: list[str]) -> Block:
        return block.with_text("\n".join(header + table_rows))

    pieces: list[Block] = []
    current: list[str] = []
    for row in rows:
        if current and size([table_block(current + [row])]) > maximum:
            pieces.append(table_block(current))
            current = []
        if not current and size([table_block([row])]) > maximum:
            pieces.extend(split_sentences(block.with_text(row), size, maximum))
            continue
        current.append(row)
    if current:
        pieces.append(table_block(current))
    return pieces


def split_large(block: Block, size, maximum: int) -> list[Block]:
    """Split by H3, then paragraphs, then table rows or lines, then sentences, then tokens."""
    if size([block]) <= maximum:
        return [block]
    parts = split_by_heading(block.text, 3)
    if len(parts) > 1:
        return split_each(
            [Block(name or block.section, block.parent_section, text) for name, text in parts],
            size,
            maximum,
        )
    paragraphs = [part for part in PARAGRAPH_SPLIT_RE.split(block.text) if part.strip()]
    if len(paragraphs) > 1:
        return split_each([block.with_text(paragraph) for paragraph in paragraphs], size, maximum)
    if is_table(block.text):
        return split_table(block, size, maximum)
    lines = [line.rstrip() for line in block.text.splitlines() if line.strip()]
    if len(lines) > 1:
        return split_each([block.with_text(line) for line in lines], size, maximum)
    return split_sentences(block, size, maximum)


def merge_short(groups: list[list[Block]], size, minimum: int, maximum: int) -> list[list[Block]]:
    if not groups:
        return []
    merged: list[list[Block]] = [list(groups[0])]
    for group in groups[1:]:
        previous = merged[-1]
        if size(previous) < minimum and size(previous + group) <= maximum:
            previous.extend(group)
        else:
            merged.append(list(group))
    if len(merged) >= 2:
        if size(merged[-1]) < minimum and size(merged[-2] + merged[-1]) <= maximum:
            merged[-2].extend(merged[-1])
            merged.pop()
    return merged


def pack(blocks: list[Block], size, minimum: int, maximum: int) -> list[list[Block]]:
    groups: list[list[Block]] = []
    current: list[Block] = []
    for block in blocks:
        if current and size(current + [block]) > maximum:
            groups.append(current)
            current = []
        current.append(block)
    if current:
        groups.append(current)
    return merge_short(groups, size, minimum, maximum)


def h2_blocks(markdown: str, title: str) -> list[Block]:
    blocks = []
    for name, text in split_by_heading(markdown, 2):
        section = name or title
        if text:
            blocks.append(Block(section, section, text))
    if not blocks:
        raise ValueError("markdown has no content")
    return blocks


def parent_groups(markdown: str, title: str) -> list[list[Block]]:
    pieces = split_each(h2_blocks(markdown, title), parent_size, PARENT_MAX_TOKENS)
    return pack(pieces, parent_size, PARENT_MIN_TOKENS, PARENT_MAX_TOKENS)


def child_groups(parent: list[Block], title: str) -> list[tuple[str, str, str]]:
    """(section, heading line, body) per child."""
    size = child_sizer(title)
    pieces = split_each(parent, size, CHILD_MAX_TOKENS)
    groups = pack(pieces, size, CHILD_MIN_TOKENS, CHILD_MAX_TOKENS)
    return [(group[0].section, heading_path(group[0]), join_blocks(group)) for group in groups]


def document_type(url: str) -> str:
    path = urlsplit(url).path.lower()
    if path.endswith(".pdf"):
        return "pdf"
    if path.endswith((".html", ".htm")):
        return "html"
    raise ValueError(f"cannot tell doc_type from {url}")


def helpcentre_qnum(meta: dict, name: str) -> str | None:
    """The qnum of a HelpCentre answer doc, None for any other doc. Taken from the URL as well
    as the sidecar, so a doc with a HelpCentre URL but no doc_type is still caught."""
    url_qnum = helpcentre.qnum_in_url(str(meta["url"]))
    if meta.get("doc_type") != HELPCENTRE_DOC_TYPE:
        if url_qnum is not None:
            raise ValueError(f"{name}: HelpCentre answer URL without doc_type {HELPCENTRE_DOC_TYPE}")
        return None
    missing = [key for key in HELPCENTRE_SIDECAR_KEYS if not meta.get(key)]
    if missing:
        raise ValueError(f"{name} missing {', '.join(missing)}")
    if meta["category"] not in CATEGORIES:
        raise ValueError(f"{name}: unknown category {meta['category']!r}")
    if url_qnum is None or helpcentre.qnum_key(url_qnum) != helpcentre.qnum_key(meta["qnum"]):
        raise ValueError(f"{name}: qnum {meta['qnum']!r} does not match the URL {meta['url']}")
    return str(meta["qnum"])


def load_clean_meta(path: Path) -> dict:
    sidecar = path.with_suffix(".json")
    if not sidecar.is_file():
        raise FileNotFoundError(f"missing sidecar for {path.name}")
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    missing = [key for key in CLEAN_KEYS if key not in meta]
    if missing:
        raise ValueError(f"{sidecar.name} missing {', '.join(missing)}")
    if not str(meta["url"]).strip() or not str(meta["title"]).strip():
        raise ValueError(f"{sidecar.name} has an empty url or title")
    return meta


def in_range(count: int, minimum: int, maximum: int) -> bool:
    return minimum <= count <= maximum


def scope_rule(url: str) -> str | None:
    """The prefix that decides this URL: a KEPT_PATH_PREFIXES or EXCLUDED_PATH_PREFIXES entry, or None."""
    url_path = urlsplit(url.strip()).path.lower()
    for prefix in KEPT_PATH_PREFIXES + EXCLUDED_PATH_PREFIXES:  # kept first: they win
        if url_path.startswith(prefix):
            return prefix
    return None


def url_in_scope(url: str) -> bool:
    rule = scope_rule(url)
    return rule is None or rule in KEPT_PATH_PREFIXES


def in_scope(path: Path) -> bool:
    return url_in_scope(str(load_clean_meta(path)["url"]))


def load_removed_urls() -> set[str]:
    """URLs in data/removed_urls.txt; an absent file means none are removed."""
    if not REMOVED_PATH.is_file():
        print(f"{REMOVED_PATH.name}: absent, skipping no URLs")
        return set()
    lines = REMOVED_PATH.read_text(encoding="utf-8").splitlines()
    urls = {line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")}
    print(f"{REMOVED_PATH.name}: {len(urls)} URLs")
    return urls


def checked_last_modified(meta: dict, name: str) -> str:
    value = str(meta["last_modified"] or "").strip()
    if not LAST_MODIFIED_RE.fullmatch(value):
        raise ValueError(f"{name}: last_modified must be YYYY-MM-DD, got {meta['last_modified']!r}")
    date.fromisoformat(value)  # rejects impossible dates like 2024-13-40
    return value


def check_sidecars(documents: list[Path]) -> None:
    """Fail the whole run if any clean .md has no .json sidecar, naming the count and the first few.
    Decided Dec 22 (Phase D1): fail loudly, never skip (AGENTS.md "Fail loudly on bad input")."""
    missing = [path.name for path in documents if not path.with_suffix(".json").is_file()]
    if missing:
        sample = "\n  ".join(missing[:MISSING_SIDECAR_SAMPLE])
        raise FileNotFoundError(
            f"{len(missing)} clean docs have no .json sidecar; re-run parse.py. First few:\n  {sample}"
        )


def check_unique_urls(documents: list[Path]) -> None:
    """Fail if two clean docs share a URL (stale files from an older parse run)."""
    owners: dict[str, str] = {}
    duplicates: list[str] = []
    for path in documents:
        url = str(load_clean_meta(path)["url"]).strip()
        if url in owners:
            duplicates.append(f"{url} ({owners[url]}, {path.name})")
        owners[url] = path.name
    if duplicates:
        sample = "\n  ".join(duplicates[:5])
        raise ValueError(
            f"{len(duplicates)} URLs appear in more than one clean doc; "
            f"clear {CLEAN_DIR} and re-run parse.py. First few:\n  {sample}"
        )


def chunk_document(path: Path) -> tuple[list[dict], int, int, int]:
    meta = load_clean_meta(path)
    markdown = path.read_text(encoding="utf-8").replace("\r\n", "\n").strip()
    if not markdown:
        raise ValueError(f"{path.name} is empty")
    markdown = normalize_headings(markdown)
    title = str(meta["title"]).strip()
    url = str(meta["url"]).strip()
    last_modified = checked_last_modified(meta, path.with_suffix(".json").name)
    doc_id = path.stem
    sidecar_name = path.with_suffix(".json").name
    is_helpcentre = helpcentre_qnum(meta, sidecar_name) is not None
    doc_type = HELPCENTRE_DOC_TYPE if is_helpcentre else document_type(url)
    records = []
    parents = 0
    parents_outside = 0
    children_outside = 0
    for parent_index, parent in enumerate(parent_groups(markdown, title)):
        parents += 1
        parent_section = parent[0].parent_section
        parent_body = join_blocks(parent)
        if not in_range(token_count(parent_body), PARENT_MIN_TOKENS, PARENT_MAX_TOKENS):
            parents_outside += 1
        parent_text = with_prefix(title, parent_section, parent_body)
        for child_index, (section, heading_line, child_body) in enumerate(child_groups(parent, title)):
            text = with_prefix(title, heading_line, child_body)
            child_tokens = token_count(text)
            if child_tokens > CHILD_MAX_TOKENS:
                raise RuntimeError(
                    f"{doc_id}:{parent_index}:{child_index} has {child_tokens} tokens "
                    f"(max {CHILD_MAX_TOKENS})"
                )
            if child_tokens < CHILD_MIN_TOKENS:
                children_outside += 1
            records.append(
                {
                    "chunk_id": f"{doc_id}:{parent_index}:{child_index}",
                    "doc_id": doc_id,
                    "url": url,
                    "title": title,
                    "section": section,
                    "category": meta["category"] if is_helpcentre else match_label(
                        "\n".join((section, title, url)), CATEGORIES
                    ),
                    "program": meta["program"],
                    "stage": match_label("\n".join((section, title)), STAGES),
                    "doc_type": doc_type,
                    "last_modified": last_modified,
                    "text": text,
                    "parent_text": parent_text,
                }
            )
    if not records:
        raise ValueError(f"no chunks produced for {path.name}")
    return records, parents, parents_outside, children_outside


def main() -> None:
    all_documents = sorted(CLEAN_DIR.glob("*.md"))
    if not all_documents:
        print("documents: 0")
        print("chunks created: 0")
        raise FileNotFoundError(f"no markdown files in {CLEAN_DIR}")
    check_sidecars(all_documents)
    check_unique_urls(all_documents)
    removed_urls = load_removed_urls()
    held_qnums = helpcentre.held_out_qnums()
    held_questions = helpcentre.held_out_questions()
    rule_counts = {prefix: 0 for prefix in KEPT_PATH_PREFIXES + EXCLUDED_PATH_PREFIXES}
    documents = []
    removed = 0
    helpcentre_docs = 0
    held_out: list[str] = []
    held_out_by_title: list[str] = []
    for path in all_documents:
        meta = load_clean_meta(path)
        url = str(meta["url"]).strip()
        qnum = helpcentre_qnum(meta, path.with_suffix(".json").name)
        if qnum is not None:
            helpcentre_docs += 1
            # Skip and count, not fail: fetch_helpcentre.py never saves these, so one here means the
            # eval set grew after the fetch (or a manual fetch); data/raw/ is never deleted, so a
            # hard failure would block every chunk run. The skip keeps it out of chunks.jsonl.
            if helpcentre.qnum_key(qnum) in held_qnums:
                held_out.append(qnum)
                continue
            # Second guard: the same question under another qnum (IRCC re-numbering or a duplicate).
            if helpcentre.normalize_question(meta["title"]) in held_questions:
                held_out_by_title.append(qnum)
                continue
        rule = scope_rule(url)
        if rule is not None:
            rule_counts[rule] += 1
        if rule is not None and rule not in KEPT_PATH_PREFIXES:
            continue
        if url in removed_urls:
            removed += 1
            continue
        documents.append(path)
    if not documents:
        raise ValueError("every clean document is excluded by EXCLUDED_PATH_PREFIXES or removed_urls.txt")

    chunks = 0
    parents = 0
    parents_outside = 0
    children_short = 0
    stage_none = 0
    category_none = 0
    with CHUNKS_TMP_PATH.open("w", encoding="utf-8", newline="\n") as handle:
        for path in documents:
            records, doc_parents, doc_parents_outside, doc_children_short = chunk_document(path)
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            chunks += len(records)
            parents += doc_parents
            parents_outside += doc_parents_outside
            children_short += doc_children_short
            stage_none += sum(record["stage"] is None for record in records)
            category_none += sum(record["category"] is None for record in records)
    CHUNKS_TMP_PATH.replace(CHUNKS_PATH)

    print(f"documents: {len(documents)}")
    held_total = len(held_out) + len(held_out_by_title)
    print(f"documents excluded: {len(all_documents) - len(documents) - removed - held_total}")
    for prefix in EXCLUDED_PATH_PREFIXES:
        print(f"  excluded by {prefix}: {rule_counts[prefix]}")
    print(f"documents kept by KEPT_PATH_PREFIXES: {sum(rule_counts[p] for p in KEPT_PATH_PREFIXES)}")
    for prefix in KEPT_PATH_PREFIXES:
        print(f"  kept by {prefix}: {rule_counts[prefix]}")
    print(f"documents skipped as removed from the sitemap: {removed}")
    print(f"HelpCentre answers ({HELPCENTRE_DOC_TYPE}) in clean: {helpcentre_docs}")
    print(f"  held out (eval qnums, not chunked): {len(held_out)} {' '.join(sorted(held_out, key=int))}")
    print(f"  held out (title equals an eval question, not chunked): {len(held_out_by_title)} "
          f"{' '.join(sorted(held_out_by_title, key=int))}")
    print(f"chunks created: {chunks}")
    print(f"parents: {parents}")
    print(f"children under {CHILD_MIN_TOKENS} tokens: {children_short}")
    print(f"parents outside {PARENT_MIN_TOKENS}-{PARENT_MAX_TOKENS}: {parents_outside}")
    print(f"stage=None: {stage_none}")
    print(f"category=None: {category_none}")


if __name__ == "__main__":
    main()
