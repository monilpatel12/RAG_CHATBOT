# sitemap_check.py - download IRCC sitemap, compare to data/raw/
import json, urllib.request, xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

SITEMAP_URL = "https://www.canada.ca/en/immigration-refugees-citizenship.sitemap.xml"
USER_AGENT = "IRCC-RAG-bot/1.0 (research crawl; respects robots.txt)"
RAW_DIR = Path("data/raw")
OUT_DIR = Path("data")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def canonical(url: str) -> str:
    p = urlsplit(url.strip())
    return urlunsplit((p.scheme.lower(), p.netloc.lower(), p.path or "/", "", ""))

def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        if r.status != 200:
            raise RuntimeError(f"{url} -> {r.status}")
        return r.read()

def parse_sitemap(data: bytes, base_url: str) -> list[str]:
    root = ET.fromstring(data)
    tag = root.tag.split("}")[-1]
    urls = []
    if tag == "sitemapindex":
        for el in root:
            loc = el.find("{*}loc")
            if loc is not None and loc.text:
                print(f"sub-sitemap: {loc.text.strip()}")
                urls += parse_sitemap(fetch(loc.text.strip()), loc.text.strip())
    elif tag == "urlset":
        for el in root:
            loc = el.find("{*}loc")
            if loc is not None and loc.text:
                urls.append(canonical(loc.text))
    else:
        raise ValueError(f"unknown sitemap root: {tag}")
    return urls

# 1. download + parse
print(f"downloading {SITEMAP_URL}")
data = fetch(SITEMAP_URL)
(OUT_DIR / "sitemap.xml").write_bytes(data)
sitemap_urls = parse_sitemap(data, SITEMAP_URL)
sitemap_set = set(sitemap_urls)
print(f"sitemap total urls: {len(sitemap_urls)}")
print(f"sitemap unique urls: {len(sitemap_set)}")

# 2. filter to English IRCC HTML only
ircc = [u for u in sitemap_set if "/en/immigration-refugees-citizenship/" in u and u.endswith(".html")]
print(f"sitemap IRCC EN html: {len(ircc)}")

# 3. load saved urls
saved = []
for jf in RAW_DIR.glob("*.json"):
    try:
        saved.append(canonical(json.loads(jf.read_text(encoding="utf-8"))["url"]))
    except Exception:
        pass
saved_set = set(saved)
print(f"saved urls: {len(saved)}")
print(f"saved unique urls: {len(saved_set)}")

# 4. compare
have = sorted(set(ircc) & saved_set)
missing = sorted(set(ircc) - saved_set)
extra = sorted(saved_set - set(ircc))
print(f"already have (in sitemap): {len(have)}")
print(f"missing (in sitemap, not saved): {len(missing)}")
print(f"extra (saved, not in sitemap): {len(extra)}")

(OUT_DIR / "missing_urls.txt").write_text("\n".join(missing) + "\n", encoding="utf-8")
(OUT_DIR / "saved_urls.txt").write_text("\n".join(sorted(saved_set)) + "\n", encoding="utf-8")
print("wrote: data/missing_urls.txt, data/saved_urls.txt")
print("missing sample:")
for u in missing[:10]:
    print(" ", u)