"""Store chunks in PostgreSQL and their vectors in pgvector tables; BM25, dense search and RRF for retrieve.py."""

import argparse
import hashlib
import json
import logging
import math
import os
import re
from datetime import date
from pathlib import Path

import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from py_rust_stemmers import SnowballStemmer

ROOT = Path(__file__).resolve().parent
CHUNKS_PATH = ROOT / "data" / "chunks.jsonl"
ENV_PATH = ROOT / ".env"
ENV_EXAMPLE_PATH = ROOT / ".env.example"

# embed_texts()'s default model: cache.py's semantic matching (off by default). The app's dense search uses the
# model retrieve.py names (Qwen3), whose vectors pipeline/embed_gpu.py writes.
EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
RRF_K = 60
BM25_K1 = 1.5
BM25_B = 0.75
UPSERT_BATCH_SIZE = 256
# Chunks per ONNX forward pass. Memory grows with batch x 512 x 512 per attention
# layer, so FastEmbed's default of 256 can use many GB of RAM.
EMBED_BATCH_SIZE = 32
# CPU threads for ONNX (ONNX_DEVICE=cpu only); leaves the rest of the machine usable during ingest.
# env ONNX_THREADS overrides this and rerank.py RERANK_THREADS (e.g. 2 on a 2-vCPU host).
EMBED_THREADS = 8
ONNX_THREADS_ENV = "ONNX_THREADS"
# Where the ONNX models (embedder, reranker) run: env ONNX_DEVICE, "cuda" or "cpu".
ONNX_DEVICE_ENV = "ONNX_DEVICE"
DEFAULT_ONNX_DEVICE = "cuda"
ONNX_PROVIDERS = {"cuda": "CUDAExecutionProvider", "cpu": "CPUExecutionProvider"}
LOG_TOP_MATCHES = 3  # best dense matches shown in the log (DEBUG)
CHUNK_ID_PREFIX = "en-immigration-refugees-citizenship-"  # cut from chunk ids in the log
# pgvector. An HNSW index search returns at most hnsw.ef_search rows (pgvector's default 40), so dense_search()
# raises it to top_k for its transaction; pgvector allows at most 1000.
HNSW_EF_SEARCH_DEFAULT = 40
HNSW_EF_SEARCH_MAX = 1000
HNSW_INDEX_SUFFIX = "_hnsw"
VECTOR_TEXT_FORMAT = "{:.9g}"  # 9 significant digits: a float32 survives the trip through text exactly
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
# Cloud hosting: a set DATABASE_URL (e.g. Neon) replaces the POSTGRES_* fields. Unset or empty: local Docker.
# It comes from .env locally, or from the host's secrets (environment variables). Never logged.
DATABASE_URL_KEY = "DATABASE_URL"
DEFAULT_POSTGRES_PORT = 5432  # libpq's default, for a DATABASE_URL without a port (shown in errors only)
POSTGRES_URL_FAILED_MESSAGE = "cannot connect to Postgres at {host}:{port}: {cause}; check DATABASE_URL"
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
POSTGRES_ENV_KEYS = (  # needed only without DATABASE_URL
    "POSTGRES_USER",
    "POSTGRES_PASSWORD",
    "POSTGRES_DB",
    "POSTGRES_HOST",
    "POSTGRES_PORT",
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
    """Postgres cannot be reached or refused the connection. The message names the cause and the fix."""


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


def optional_env(name: str) -> str:
    return os.environ.get(name, "").strip()


def load_config() -> dict:
    """Connection settings: DATABASE_URL when set, else the local Docker fields (all required then)."""
    load_env_file(ENV_PATH)
    load_env_file(ENV_EXAMPLE_PATH)
    config = {DATABASE_URL_KEY: optional_env(DATABASE_URL_KEY)}
    if not config[DATABASE_URL_KEY]:
        config.update({key: require_env(key) for key in POSTGRES_ENV_KEYS})
        config["POSTGRES_PORT"] = int(config["POSTGRES_PORT"])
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


def onnx_threads(default: int) -> int:
    """CPU threads for one ONNX model: env ONNX_THREADS if set (a positive integer), else the caller's default."""
    raw = os.environ.get(ONNX_THREADS_ENV, "").strip()
    if not raw:
        return default
    if not raw.isdigit() or int(raw) < 1:
        raise ValueError(f"{ONNX_THREADS_ENV} must be a positive integer, got {raw!r}")
    return int(raw)


def onnx_options(threads: int) -> dict:
    """Keyword arguments for a FastEmbed model on ONNX_DEVICE. For cuda, loads the CUDA/cuDNN DLLs once.
    threads is the default CPU thread count; env ONNX_THREADS overrides it."""
    global _cuda_dlls_loaded
    device = onnx_device()
    provider = ONNX_PROVIDERS[device]
    if device == "cpu":
        return {"providers": [provider], "threads": onnx_threads(threads)}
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


def postgres_connect(config: dict):
    """A Postgres connection, or ServiceUnavailable with the real cause (and the Docker hint only when nothing
    answered)."""
    if config[DATABASE_URL_KEY]:
        return postgres_connect_url(config[DATABASE_URL_KEY])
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


def postgres_connect_url(url: str):
    """A connection from DATABASE_URL (cloud). The error names host and port only, never the URL (it holds the
    password)."""
    try:
        return psycopg.connect(url, row_factory=dict_row, connect_timeout=POSTGRES_CONNECT_TIMEOUT)
    except psycopg.OperationalError as exc:
        parts = psycopg.conninfo.conninfo_to_dict(url)
        lines = [line.strip() for line in str(exc).splitlines() if line.strip()]
        cause = (lines or [type(exc).__name__])[0]
        raise ServiceUnavailable(
            POSTGRES_URL_FAILED_MESSAGE.format(
                host=parts.get("host", "?"), port=parts.get("port", DEFAULT_POSTGRES_PORT), cause=cause
            )
        ) from exc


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


def _vector_table(table: str) -> sql.Identifier:
    return sql.Identifier(table)


def vector_literal(vector) -> str:
    """A vector as pgvector text input: "[0.1,0.2,...]"."""
    return "[" + ",".join(VECTOR_TEXT_FORMAT.format(float(value)) for value in vector) + "]"


def ensure_vector_table(conn, table: str, size: int) -> None:
    """The pgvector extension and the table (chunk_id -> text hash, embedding). Its rows go with their chunk:
    ingest.py deleting a stale chunk deletes its vector. Raises if the table exists with another vector size."""
    if size <= 0:
        raise ValueError("vector size must be > 0")
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        cur.execute(
            sql.SQL(
                """
                CREATE TABLE IF NOT EXISTS {table} (
                    chunk_id TEXT PRIMARY KEY REFERENCES chunks (chunk_id) ON DELETE CASCADE,
                    text_sha256 TEXT NOT NULL,
                    embedding vector({size}) NOT NULL
                )
                """
            ).format(table=_vector_table(table), size=sql.Literal(size))
        )
        cur.execute(
            "SELECT atttypmod AS size FROM pg_attribute WHERE attrelid = %s::regclass AND attname = 'embedding'",
            (table,),
        )
        stored = int(cur.fetchone()["size"])
    if stored != size:
        raise RuntimeError(f"{table} holds vectors of size {stored}, expected {size}; drop the table first")
    conn.commit()


def ensure_vector_index(conn, table: str) -> None:
    """The HNSW cosine index for dense_search(). Built once, after the bulk load (faster than row by row)."""
    with conn.cursor() as cur:
        cur.execute(
            sql.SQL("CREATE INDEX IF NOT EXISTS {index} ON {table} USING hnsw (embedding vector_cosine_ops)").format(
                index=sql.Identifier(table + HNSW_INDEX_SUFFIX), table=_vector_table(table)
            )
        )
    conn.commit()


def vector_table_exists(conn, table: str) -> bool:
    with conn.cursor() as cur:
        cur.execute("SELECT to_regclass(%s) IS NOT NULL AS found", (table,))
        return bool(cur.fetchone()["found"])


def vector_count(conn, table: str) -> int:
    with conn.cursor() as cur:
        cur.execute(sql.SQL("SELECT count(*) AS n FROM {}").format(_vector_table(table)))
        return int(cur.fetchone()["n"])


def stored_vector_hashes(conn, table: str) -> dict[str, str]:
    """chunk_id -> text hash of the chunk text each stored vector was made from."""
    with conn.cursor() as cur:
        cur.execute(sql.SQL("SELECT chunk_id, text_sha256 FROM {}").format(_vector_table(table)))
        return {row["chunk_id"]: row["text_sha256"] for row in cur.fetchall()}


def store_vectors(conn, table: str, rows: list[tuple[str, str, list[float]]]) -> None:
    """Upsert (chunk_id, text hash, vector) rows. Every chunk_id must already be in chunks."""
    if not rows:
        return
    with conn.cursor() as cur:
        cur.executemany(
            sql.SQL(
                """
                INSERT INTO {} (chunk_id, text_sha256, embedding) VALUES (%s, %s, %s::vector)
                ON CONFLICT (chunk_id) DO UPDATE SET
                    text_sha256 = EXCLUDED.text_sha256,
                    embedding = EXCLUDED.embedding
                """
            ).format(_vector_table(table)),
            [(chunk_id, digest, vector_literal(vector)) for chunk_id, digest, vector in rows],
        )
    conn.commit()


def dense_search(conn, vector: list[float], top_k: int, table: str) -> list[str]:
    """chunk_ids of the top_k vectors closest to vector (cosine), best first; ties by chunk_id."""
    if not 1 <= top_k <= HNSW_EF_SEARCH_MAX:
        raise ValueError(f"top_k must be 1 to {HNSW_EF_SEARCH_MAX}, got {top_k}")
    with conn.cursor() as cur:
        # For this transaction only; without it the index search would stop at 40 rows.
        cur.execute("SELECT set_config('hnsw.ef_search', %s, true)", (str(max(top_k, HNSW_EF_SEARCH_DEFAULT)),))
        cur.execute(
            sql.SQL(
                "SELECT chunk_id, embedding <=> %(vector)s::vector AS distance FROM {} "
                "ORDER BY embedding <=> %(vector)s::vector LIMIT %(top_k)s"
            ).format(_vector_table(table)),
            {"vector": vector_literal(vector), "top_k": top_k},
        )
        scored = [(float(row["distance"]), row["chunk_id"]) for row in cur.fetchall()]
    scored.sort()  # equal distances come back in any order; ties by chunk_id
    for rank, (distance, chunk_id) in enumerate(scored[:LOG_TOP_MATCHES], start=1):
        log.debug("  dense #%d similarity=%.3f %s", rank, 1.0 - distance, chunk_id.removeprefix(CHUNK_ID_PREFIX))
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


def ingest_mode() -> None:
    """chunks.jsonl -> Postgres: upsert every chunk, delete stale ones (their vectors go with them). Vectors are
    written by pipeline/embed_gpu.py, which re-embeds only new or changed chunks."""
    wanted = load_wanted_hashes(CHUNKS_PATH)
    total = len(wanted)
    processed = 0
    with postgres_connect(load_config()) as conn:
        ensure_table(conn)
        print(f"stale postgres rows deleted: {delete_stale_rows(conn, wanted)}")
        for batch in iter_chunk_batches(CHUNKS_PATH, UPSERT_BATCH_SIZE):
            store_postgres(conn, batch)
            processed += len(batch)
        stored = postgres_chunk_count(conn)
    print(f"chunks stored: {processed} / {total} (rows in postgres: {stored})")
    print(r"next: .venv-gpu\Scripts\python.exe pipeline\embed_gpu.py (embeds new or changed chunks)")


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    log.setLevel(logging.INFO)  # shows the device each model runs on
    parser = argparse.ArgumentParser(description="Store data/chunks.jsonl in Postgres (retrieval: retrieve.py)")
    parser.add_argument("--ingest", action="store_true", required=True, help="store the chunks")
    parser.parse_args()
    ingest_mode()


if __name__ == "__main__":
    main()
