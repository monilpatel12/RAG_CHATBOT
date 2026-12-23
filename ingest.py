"""Store chunk metadata in PostgreSQL, vectors in Qdrant, and retrieve with BM25 + dense RRF."""

import argparse
import hashlib
import json
import logging
import math
import os
import re
import uuid
from datetime import date
from pathlib import Path

import psycopg
from psycopg.rows import dict_row
from py_rust_stemmers import SnowballStemmer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointIdsList, PointStruct, VectorParams

ROOT = Path(__file__).resolve().parent
CHUNKS_PATH = ROOT / "data" / "chunks.jsonl"
ENV_PATH = ROOT / ".env"
ENV_EXAMPLE_PATH = ROOT / ".env.example"

COLLECTION_NAME = "ircc_chunks"
EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
BM25_TOP_K = 50
DENSE_TOP_K = 50
RESULT_TOP_K = 6
RRF_K = 60
BM25_K1 = 1.5
BM25_B = 0.75
UPSERT_BATCH_SIZE = 256
# Chunks per ONNX forward pass. Memory grows with batch x 512 x 512 per attention
# layer, so FastEmbed's default of 256 can use many GB of RAM.
EMBED_BATCH_SIZE = 32
# CPU threads for ONNX (ONNX_DEVICE=cpu only); leaves the rest of the machine usable during ingest.
EMBED_THREADS = 8
# Where the ONNX models (embedder, reranker) run: env ONNX_DEVICE, "cuda" or "cpu".
ONNX_DEVICE_ENV = "ONNX_DEVICE"
DEFAULT_ONNX_DEVICE = "cuda"
ONNX_PROVIDERS = {"cuda": "CUDAExecutionProvider", "cpu": "CPUExecutionProvider"}
SCROLL_PAGE_SIZE = 1000
DELETE_BATCH_SIZE = 1000
LOG_TOP_MATCHES = 3  # best Qdrant matches shown in the log
CHUNK_ID_PREFIX = "en-immigration-refugees-citizenship-"  # cut from chunk ids in the log
TEXT_HASH_KEY = "text_sha256"
# Seconds to wait for Postgres before failing (Docker down would otherwise hang or fail with a bare libpq error).
# psycopg applies it per address: "localhost" resolves to ::1 and 127.0.0.1, so a stopped Docker fails in ~2x this.
POSTGRES_CONNECT_TIMEOUT = 5
DOCKER_HINT = "check that Docker is running: docker compose up -d"
# How postgres_connect() reads a psycopg.OperationalError. A line with the server's "FATAL:" means Postgres
# answered and refused (wrong password, missing database): no Docker hint. Otherwise these markers (lowercase)
# mean nothing answered (container stopped, Docker down): Docker hint. Anything else: the cause only.
POSTGRES_SERVER_ERROR_MARKER = "FATAL:"
# "server closed the connection unexpectedly" and the server's own "starting up" / "shutting down" FATAL lines
# come from a container that is starting or stopping: also the Docker hint.
POSTGRES_UNREACHABLE_MARKERS = (
    "connection refused", "timeout expired", "is the server running", "server closed the connection unexpectedly",
)
POSTGRES_TRANSIENT_SERVER_MARKERS = ("starting up", "shutting down")
POSTGRES_UNREACHABLE_MESSAGE = (
    "cannot connect to Postgres at {host}:{port} (timeout {timeout} s per address): {cause}; " + DOCKER_HINT
)
POSTGRES_REJECTED_MESSAGE = (
    "Postgres at {host}:{port} refused the connection: {cause}; "
    "check POSTGRES_USER, POSTGRES_PASSWORD and POSTGRES_DB in .env"
)
POSTGRES_FAILED_MESSAGE = (
    "cannot connect to Postgres at {host}:{port}: {cause}; check POSTGRES_HOST and POSTGRES_PORT in .env"
)
# Ties (857 chunks have identical text, so equal scores) are broken by chunk_id in BM25, dense and RRF
# ordering, so every run returns the same order.

CHUNK_KEYS = (
    "chunk_id",
    "doc_id",
    "url",
    "title",
    "section",
    "category",
    "program",
    "stage",
    "doc_type",
    "last_modified",
    "text",
    "parent_text",
)
ENV_KEYS = (
    "POSTGRES_USER",
    "POSTGRES_PASSWORD",
    "POSTGRES_DB",
    "POSTGRES_HOST",
    "POSTGRES_PORT",
    "QDRANT_HOST",
    "QDRANT_HTTP_PORT",
)
TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    "a an the and or but if of to in on at for from by with as is are was were be been do does did can could "
    "should would will shall may might must i me my we our you your he she it its they them their this that these "
    "those what which who whom how when where why am not no so than then there here have has had about into".split()
)
STEMMER = SnowballStemmer("english")

log = logging.getLogger("ingest")


class ServiceUnavailable(RuntimeError):
    """Postgres or Qdrant cannot be reached or refused the connection. The message names the cause and the fix."""


def load_env_file(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"missing environment variable {name}")
    return value


def load_config() -> dict:
    load_env_file(ENV_PATH)
    load_env_file(ENV_EXAMPLE_PATH)
    config = {key: require_env(key) for key in ENV_KEYS}
    config["POSTGRES_PORT"] = int(config["POSTGRES_PORT"])
    config["QDRANT_HTTP_PORT"] = int(config["QDRANT_HTTP_PORT"])
    return config


def parse_chunk_line(path: Path, line_number: int, line: str, seen: set[str]) -> dict:
    try:
        record = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path.name}:{line_number} is not JSON") from exc
    missing = [key for key in CHUNK_KEYS if key not in record]
    if missing:
        raise ValueError(f"{path.name}:{line_number} missing {', '.join(missing)}")
    chunk_id = str(record["chunk_id"]).strip()
    url = str(record["url"]).strip()
    text = str(record["text"]).strip()
    if not chunk_id or not url or not text:
        raise ValueError(f"{path.name}:{line_number} has empty chunk_id, url, or text")
    if chunk_id in seen:
        raise ValueError(f"duplicate chunk_id {chunk_id}")
    seen.add(chunk_id)
    record["chunk_id"] = chunk_id
    record["url"] = url
    record["text"] = text
    try:
        record["last_modified"] = date.fromisoformat(str(record["last_modified"]))
    except ValueError as exc:
        raise ValueError(f"{path.name}:{line_number} last_modified is not YYYY-MM-DD") from exc
    return record


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_wanted_hashes(path: Path) -> dict[str, str]:
    """chunk_id -> sha256(text) for every chunk in chunks.jsonl (also validates the file)."""
    if not path.is_file():
        raise FileNotFoundError(path)
    wanted: dict[str, str] = {}
    for batch in iter_chunk_batches(path, UPSERT_BATCH_SIZE):
        for chunk in batch:
            wanted[chunk["chunk_id"]] = text_hash(chunk["text"])
    if not wanted:
        raise ValueError(f"{path} has no chunks")
    return wanted


def iter_chunk_batches(path: Path, batch_size: int):
    batch: list[dict] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            batch.append(parse_chunk_line(path, line_number, line, seen))
            if len(batch) == batch_size:
                yield batch
                batch = []
    if batch:
        yield batch


def ensure_collection(client: QdrantClient, size: int) -> bool:
    """Keep the collection if its vector size matches; otherwise recreate it. True if created."""
    if size <= 0:
        raise RuntimeError("embedding vector is empty")
    if client.collection_exists(COLLECTION_NAME):
        vectors = client.get_collection(COLLECTION_NAME).config.params.vectors
        if isinstance(vectors, VectorParams) and vectors.size == size:
            return False
        client.delete_collection(COLLECTION_NAME)
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=size, distance=Distance.COSINE),
    )
    return True


def qdrant_hashes(client: QdrantClient) -> dict[str, str]:
    """chunk_id -> stored text hash for every point already in Qdrant."""
    found: dict[str, str] = {}
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=SCROLL_PAGE_SIZE,
            offset=offset,
            with_payload=["chunk_id", TEXT_HASH_KEY],
            with_vectors=False,
        )
        for point in points:
            payload = point.payload or {}
            chunk_id = payload.get("chunk_id")
            if not chunk_id:
                raise RuntimeError(f"Qdrant point {point.id} has no chunk_id")
            found[str(chunk_id)] = str(payload.get(TEXT_HASH_KEY) or "")
        if offset is None:
            return found


def delete_qdrant_points(client: QdrantClient, chunk_ids: list[str]) -> None:
    for start in range(0, len(chunk_ids), DELETE_BATCH_SIZE):
        ids = [point_id(chunk_id) for chunk_id in chunk_ids[start : start + DELETE_BATCH_SIZE]]
        client.delete(collection_name=COLLECTION_NAME, points_selector=PointIdsList(points=ids))


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def tokenize_stemmed(text: str) -> list[str]:
    """tokenize(), minus stopwords, stemmed: "applying for permits" -> ["appli", "permit"]."""
    return STEMMER.stem_words([token for token in tokenize(text) if token not in STOPWORDS])


class Bm25Index:
    def __init__(self, rows: list[tuple[str, str]], tokenizer=tokenize) -> None:
        self.tokenizer = tokenizer  # the documents and the query must use the same one
        self.chunk_ids = [chunk_id for chunk_id, _ in rows]
        self.docs = [tokenizer(text) for _, text in rows]
        self.doc_len = [len(doc) for doc in self.docs]
        total = sum(self.doc_len)
        if not self.docs or total == 0:
            raise ValueError("BM25 index has no tokens")
        self.avgdl = total / len(self.docs)
        self.df: dict[str, int] = {}
        self.tf: list[dict[str, int]] = []
        for doc in self.docs:
            counts: dict[str, int] = {}
            for token in doc:
                counts[token] = counts.get(token, 0) + 1
            self.tf.append(counts)
            for token in counts:
                self.df[token] = self.df.get(token, 0) + 1

    def search(self, query: str, top_k: int) -> list[str]:
        tokens = self.tokenizer(query)
        if not tokens:
            if self.tokenizer is tokenize:
                raise ValueError("query has no tokens")
            return []  # only stopwords; dense search still answers
        scored: list[tuple[float, str]] = []
        for index, counts in enumerate(self.tf):
            score = 0.0
            length = self.doc_len[index]
            for token in tokens:
                frequency = counts.get(token)
                if not frequency:
                    continue
                doc_freq = self.df[token]
                idf = math.log(1.0 + (len(self.docs) - doc_freq + 0.5) / (doc_freq + 0.5))
                denom = frequency + BM25_K1 * (1.0 - BM25_B + BM25_B * length / self.avgdl)
                score += idf * (frequency * (BM25_K1 + 1.0)) / denom
            if score > 0:
                scored.append((score, self.chunk_ids[index]))
        scored.sort(key=lambda item: (-item[0], item[1]))  # ties by chunk_id
        return [chunk_id for _, chunk_id in scored[:top_k]]


_cuda_dlls_loaded = False
_embedders: dict = {}  # model name -> loaded TextEmbedding


def onnx_device() -> str:
    """ONNX_DEVICE from the environment: "cuda" (default) or "cpu"."""
    device = os.environ.get(ONNX_DEVICE_ENV, DEFAULT_ONNX_DEVICE).strip().lower()
    if device not in ONNX_PROVIDERS:
        raise ValueError(f"{ONNX_DEVICE_ENV} must be one of {', '.join(ONNX_PROVIDERS)}, got {device!r}")
    return device


def onnx_options(threads: int) -> dict:
    """Keyword arguments for a FastEmbed model on ONNX_DEVICE. For cuda, loads the CUDA/cuDNN DLLs once."""
    global _cuda_dlls_loaded
    device = onnx_device()
    provider = ONNX_PROVIDERS[device]
    if device == "cpu":
        return {"providers": [provider], "threads": threads}
    import onnxruntime

    if not _cuda_dlls_loaded:
        onnxruntime.preload_dlls()  # CUDA and cuDNN DLLs from the nvidia-*-cu12 pip packages in the venv
        _cuda_dlls_loaded = True
    if provider not in onnxruntime.get_available_providers():
        raise RuntimeError(
            f"{provider} not available; use .venv-gpu (onnxruntime-gpu), or set {ONNX_DEVICE_ENV}=cpu"
        )
    return {"providers": [provider]}


def check_onnx_provider(model, model_name: str) -> None:
    """Raise if CUDA was asked for but onnxruntime fell back to the CPU (it does so without an error)."""
    in_use = model.model.model.get_providers()  # FastEmbed wrapper -> ONNX model -> InferenceSession
    wanted = ONNX_PROVIDERS[onnx_device()]
    if in_use[0] != wanted:
        raise RuntimeError(f"{model_name}: asked for {wanted}, but onnxruntime uses {in_use}")
    log.info("%s runs on %s", model_name, in_use[0])


def _get_embedder(model_name: str):
    if model_name not in _embedders:
        options = onnx_options(EMBED_THREADS)
        from fastembed import TextEmbedding

        embedder = TextEmbedding(model_name=model_name, **options)
        check_onnx_provider(embedder, model_name)
        _embedders[model_name] = embedder
    return _embedders[model_name]


def embed_texts(texts: list[str], model_name: str = EMBEDDING_MODEL) -> list[list[float]]:
    if not texts:
        raise ValueError("no texts to embed")
    embedder = _get_embedder(model_name)
    vectors = [vector.tolist() for vector in embedder.embed(texts, batch_size=EMBED_BATCH_SIZE)]
    if len(vectors) != len(texts):
        raise RuntimeError("embedding count does not match texts")
    if not vectors[0]:
        raise RuntimeError(f"{model_name} returned an empty vector")
    return vectors


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def postgres_connect(config: dict):
    """A Postgres connection, or ServiceUnavailable with the real cause (and the Docker hint only when nothing
    answered)."""
    host, port = config["POSTGRES_HOST"], config["POSTGRES_PORT"]
    try:
        return psycopg.connect(
            host=host,
            port=port,
            dbname=config["POSTGRES_DB"],
            user=config["POSTGRES_USER"],
            password=config["POSTGRES_PASSWORD"],
            row_factory=dict_row,
            connect_timeout=POSTGRES_CONNECT_TIMEOUT,
        )
    except psycopg.OperationalError as exc:
        raise ServiceUnavailable(postgres_error_message(exc, host, port)) from exc


def postgres_error_message(exc: psycopg.OperationalError, host: str, port: int) -> str:
    """The message for a failed connect: the first server line (FATAL: ...) if Postgres answered, else the
    first line of the error."""
    lines = [line.strip() for line in str(exc).splitlines() if line.strip()]
    server_lines = [line for line in lines if POSTGRES_SERVER_ERROR_MARKER in line]
    cause = (server_lines or lines or [type(exc).__name__])[0]
    if server_lines and not any(marker in cause.lower() for marker in POSTGRES_TRANSIENT_SERVER_MARKERS):
        template = POSTGRES_REJECTED_MESSAGE
    elif server_lines or isinstance(exc, psycopg.errors.ConnectionTimeout) or any(
        marker in str(exc).lower() for marker in POSTGRES_UNREACHABLE_MARKERS
    ):
        template = POSTGRES_UNREACHABLE_MESSAGE
    else:
        template = POSTGRES_FAILED_MESSAGE
    return template.format(host=host, port=port, timeout=POSTGRES_CONNECT_TIMEOUT, cause=cause)


def ensure_table(conn) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                url TEXT NOT NULL,
                title TEXT NOT NULL,
                section TEXT,
                category TEXT,
                program TEXT,
                stage TEXT,
                doc_type TEXT NOT NULL,
                text TEXT NOT NULL,
                parent_text TEXT NOT NULL
            )
            """
        )
        # Upgrade an existing table in place; every row gets a value on the next upsert.
        cur.execute("ALTER TABLE chunks ADD COLUMN IF NOT EXISTS last_modified DATE")
    conn.commit()


def delete_stale_rows(conn, wanted: dict[str, str]) -> int:
    with conn.cursor() as cur:
        cur.execute("DELETE FROM chunks WHERE NOT (chunk_id = ANY(%s))", (list(wanted),))
        deleted = cur.rowcount
    conn.commit()
    return deleted


def postgres_chunk_count(conn) -> int:
    with conn.cursor() as cur:
        cur.execute("SELECT count(*) AS n FROM chunks")
        return int(cur.fetchone()["n"])


def postgres_bm25_rows(conn) -> list[tuple[str, str]]:
    with conn.cursor() as cur:
        cur.execute("SELECT chunk_id, text FROM chunks ORDER BY chunk_id")
        return [(row["chunk_id"], row["text"]) for row in cur.fetchall()]


def store_postgres(conn, chunks: list[dict]) -> None:
    with conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO chunks (
                chunk_id, doc_id, url, title, section, category, program, stage,
                doc_type, last_modified, text, parent_text
            ) VALUES (
                %(chunk_id)s, %(doc_id)s, %(url)s, %(title)s, %(section)s, %(category)s,
                %(program)s, %(stage)s, %(doc_type)s, %(last_modified)s, %(text)s, %(parent_text)s
            )
            ON CONFLICT (chunk_id) DO UPDATE SET
                doc_id = EXCLUDED.doc_id,
                url = EXCLUDED.url,
                title = EXCLUDED.title,
                section = EXCLUDED.section,
                category = EXCLUDED.category,
                program = EXCLUDED.program,
                stage = EXCLUDED.stage,
                doc_type = EXCLUDED.doc_type,
                last_modified = EXCLUDED.last_modified,
                text = EXCLUDED.text,
                parent_text = EXCLUDED.parent_text
            """,
            chunks,
        )
    conn.commit()


def store_qdrant(client: QdrantClient, chunks: list[dict], vectors: list[list[float]]) -> None:
    if len(chunks) != len(vectors):
        raise RuntimeError("chunk count and vector count differ")
    if not vectors or not vectors[0]:
        raise RuntimeError("embedding vector is empty")
    points = [
        PointStruct(
            id=point_id(str(chunk["chunk_id"])),
            vector=vector,
            payload={
                "chunk_id": str(chunk["chunk_id"]),
                TEXT_HASH_KEY: text_hash(str(chunk["text"])),
            },
        )
        for chunk, vector in zip(chunks, vectors)
    ]
    for start in range(0, len(points), UPSERT_BATCH_SIZE):
        client.upsert(collection_name=COLLECTION_NAME, points=points[start : start + UPSERT_BATCH_SIZE])


def dense_search(
    client: QdrantClient, vector: list[float], top_k: int, collection: str = COLLECTION_NAME
) -> list[str]:
    found = client.query_points(
        collection_name=collection,
        query=vector,
        limit=top_k,
        with_payload=True,
    )
    scored: list[tuple[float, str]] = []
    for point in found.points:
        payload = point.payload or {}
        chunk_id = payload.get("chunk_id")
        if not chunk_id:
            raise RuntimeError(f"Qdrant point {point.id} has no chunk_id")
        scored.append((point.score, str(chunk_id)))
    scored.sort(key=lambda item: (-item[0], item[1]))  # Qdrant orders equal scores arbitrarily; ties by chunk_id
    for rank, (score, chunk_id) in enumerate(scored[:LOG_TOP_MATCHES], start=1):
        log.debug("  qdrant #%d similarity=%.3f %s", rank, score, chunk_id.removeprefix(CHUNK_ID_PREFIX))
    return [chunk_id for _, chunk_id in scored]


def reciprocal_rank_fusion(rankings: list[list[str]], top_k: int) -> list[str]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank)
    ordered = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))  # ties by chunk_id
    return ordered[:top_k]


def fetch_chunks(conn, chunk_ids: list[str]) -> list[dict]:
    if not chunk_ids:
        return []
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT chunk_id, doc_id, url, title, section, category, program, stage,
                   doc_type, last_modified, text, parent_text
            FROM chunks
            WHERE chunk_id = ANY(%s)
            """,
            (chunk_ids,),
        )
        rows = list(cur.fetchall())
    by_id = {row["chunk_id"]: row for row in rows}
    missing = [chunk_id for chunk_id in chunk_ids if chunk_id not in by_id]
    if missing:
        raise RuntimeError(f"postgres is missing chunk_id values: {', '.join(missing)}")
    return [by_id[chunk_id] for chunk_id in chunk_ids]


def fetch_urls(conn, chunk_ids: list[str]) -> dict[str, str]:
    """chunk_id -> url, in one query and without loading the texts."""
    with conn.cursor() as cur:
        cur.execute("SELECT chunk_id, url FROM chunks WHERE chunk_id = ANY(%s)", (chunk_ids,))
        urls = {row["chunk_id"]: row["url"] for row in cur.fetchall()}
    missing = [chunk_id for chunk_id in chunk_ids if chunk_id not in urls]
    if missing:
        raise RuntimeError(f"postgres is missing chunk_id values: {', '.join(missing)}")
    return urls


def fetch_page_titles(conn) -> dict[str, str]:
    """url -> page title, for every page in Postgres (one row per page)."""
    with conn.cursor() as cur:
        cur.execute("SELECT DISTINCT url, title FROM chunks")
        return {row["url"]: row["title"] for row in cur.fetchall()}


def print_results(rows: list[dict]) -> None:
    print(f"results: {len(rows)}")
    urls_ok = True
    for index, row in enumerate(rows, start=1):
        url = str(row.get("url") or "").strip()
        if not url:
            urls_ok = False
        print(f"{index}. {url}")
    has_six = len(rows) == RESULT_TOP_K and urls_ok
    print(f"returned_6_with_urls: {'yes' if has_six else 'no'}")
    if not has_six:
        raise SystemExit(1)


def qdrant_client(config: dict) -> QdrantClient:
    return QdrantClient(host=config["QDRANT_HOST"], port=config["QDRANT_HTTP_PORT"])


def ingest_mode() -> None:
    wanted = load_wanted_hashes(CHUNKS_PATH)
    total = len(wanted)
    config = load_config()
    client = qdrant_client(config)
    probe = embed_texts(["."])
    size = len(probe[0])
    del probe
    print(f"embedding model: {EMBEDDING_MODEL}")
    print(f"embedding dims: {size}")
    created = ensure_collection(client, size)
    existing = {} if created else qdrant_hashes(client)
    stale_points = [chunk_id for chunk_id in existing if chunk_id not in wanted]
    delete_qdrant_points(client, stale_points)
    done = {chunk_id for chunk_id, digest in existing.items() if wanted.get(chunk_id) == digest}
    print(f"collection: {'created' if created else 'kept'}")
    print(f"stale qdrant points deleted: {len(stale_points)}")
    print(f"already embedded: {len(done)} / {total}")

    processed = 0
    embedded = 0
    with postgres_connect(config) as conn:
        ensure_table(conn)
        print(f"stale postgres rows deleted: {delete_stale_rows(conn, wanted)}")
        for batch in iter_chunk_batches(CHUNKS_PATH, UPSERT_BATCH_SIZE):
            to_embed = [chunk for chunk in batch if chunk["chunk_id"] not in done]
            # Upsert every row (cheap) so metadata changes always reach Postgres;
            # only embedding is skipped. Postgres first, so every Qdrant point has its row.
            store_postgres(conn, batch)
            if to_embed:
                vectors = embed_texts([str(chunk["text"]) for chunk in to_embed])
                if len(vectors[0]) != size:
                    raise RuntimeError("embedding size does not match the collection")
                store_qdrant(client, to_embed, vectors)
                del vectors
            processed += len(batch)
            embedded += len(to_embed)
            if to_embed:
                print(f"processed {processed} / {total} chunks (embedded this run: {embedded})")
    print(f"chunks embedded this run: {embedded}")
    print(f"chunks stored: {total}")


def query_mode(query: str) -> None:
    config = load_config()
    query_vector = embed_texts([query])[0]
    print(f"embedding model: {EMBEDDING_MODEL}")
    print(f"embedding dims: {len(query_vector)}")
    client = qdrant_client(config)
    with postgres_connect(config) as conn:
        rows = postgres_bm25_rows(conn)
        if not rows:
            raise ValueError("postgres has no chunks; run --ingest first")
        bm25 = Bm25Index(rows)
        fused = reciprocal_rank_fusion(
            [
                bm25.search(query, BM25_TOP_K),
                dense_search(client, query_vector, DENSE_TOP_K),
            ],
            RESULT_TOP_K,
        )
        print_results(fetch_chunks(conn, fused))


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    log.setLevel(logging.INFO)  # shows the device each model runs on
    parser = argparse.ArgumentParser(description="Store chunks or run hybrid retrieval")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--ingest", action="store_true")
    mode.add_argument("--query")
    args = parser.parse_args()
    if args.ingest:
        ingest_mode()
        return
    query = args.query.strip()
    if not query:
        raise ValueError("--query is empty")
    query_mode(query)


if __name__ == "__main__":
    main()
