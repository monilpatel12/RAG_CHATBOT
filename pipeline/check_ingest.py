# check_ingest.py - is ingest done or half?
import os
from pathlib import Path
import psycopg
import requests

for line in Path(".env").read_text().splitlines():
    if "=" in line and not line.startswith("#"):
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())

with psycopg.connect(host=os.environ["POSTGRES_HOST"], port=int(os.environ["POSTGRES_PORT"]), dbname=os.environ["POSTGRES_DB"], user=os.environ["POSTGRES_USER"], password=os.environ["POSTGRES_PASSWORD"]) as conn:
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM chunks")
        print(f"postgres chunks: {cur.fetchone()[0]}")

r = requests.get(f"http://{os.environ['QDRANT_HOST']}:{os.environ['QDRANT_HTTP_PORT']}/collections/ircc_chunks", timeout=10)
print(f"qdrant points: {r.json()['result']['points_count']}")
with Path("data/chunks.jsonl").open(encoding="utf-8") as chunks_file:
    print(f"expected (lines in data/chunks.jsonl): {sum(1 for line in chunks_file if line.strip())}")