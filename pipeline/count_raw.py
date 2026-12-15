# count_raw.py - count what the stopped crawl actually saved
import json, hashlib
from pathlib import Path
from collections import Counter

raw = Path("data/raw")
html = sorted(raw.glob("*.html"))
pdf = sorted(raw.glob("*.pdf"))
js = sorted(raw.glob("*.json"))

urls = []
hashes = []
missing_json = []
for f in html + pdf:
    side = f.with_suffix(".json")
    if not side.is_file():
        missing_json.append(f.name)
        continue
    try:
        m = json.loads(side.read_text(encoding="utf-8"))
        urls.append(m.get("url", ""))
        hashes.append(m.get("sha256", ""))
    except Exception as e:
        missing_json.append(f"{f.name}: {e}")

print(f"html files: {len(html)}")
print(f"pdf files: {len(pdf)}")
print(f"json files: {len(js)}")
print(f"total files: {len(html) + len(pdf) + len(js)}")
print(f"unique urls: {len(set(urls))}")
print(f"duplicate urls: {len(urls) - len(set(urls))}")
print(f"unique sha256: {len(set(hashes))}")
print(f"duplicate sha256: {len(hashes) - len(set(hashes))}")
print(f"files missing json: {len(missing_json)}")
if missing_json:
    print("missing:", missing_json[:5])
total_mb = sum(p.stat().st_size for p in html + pdf) / 1024 / 1024
print(f"total size MB: {total_mb:.1f}")
print("sample urls:")
for u in sorted(set(urls))[:5]:
    print(" ", u)