"""Embed data/chunks.jsonl on the GPU with Qwen3-Embedding-0.6B into the pgvector table ircc_chunks_qwen3.

The app's dense search reads this table (retrieve.py EMBEDDING = "qwen3"). Run ingest.py --ingest first: every
vector belongs to a chunk row in Postgres. Run it with the GPU venv, not the global Python:
  .venv-gpu\\Scripts\\python.exe pipeline\\embed_gpu.py --limit 64     quick check: GPU in use, speed
  .venv-gpu\\Scripts\\python.exe pipeline\\embed_gpu.py       everything (resumes; skips unchanged chunks)
Documents get no prefix. Queries need Qwen3's "Instruct: ...\\nQuery:" prefix, which retrieve.py adds.
Stale vectors need no cleanup here: ingest.py deleting a chunk deletes its vector.
"""

import argparse
import sys
import time
from pathlib import Path

import onnxruntime

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # ingest.py is in the project root
from ingest import (  # noqa: E402
    CHUNKS_PATH,
    ensure_vector_index,
    ensure_vector_table,
    iter_chunk_batches,
    load_config,
    postgres_chunk_count,
    postgres_connect,
    store_vectors,
    stored_vector_hashes,
    text_hash,
    vector_count,
)

MODEL = "Qwen/Qwen3-Embedding-0.6B"  # fp32 ONNX; the int8 "-Q" variant is meant for CPU, not CUDA
VECTOR_TABLE = "ircc_chunks_qwen3"
VECTOR_SIZE = 1024
CUDA_PROVIDER = "CUDAExecutionProvider"
EMBED_BATCH_SIZE = 16  # texts are sorted by length first, so a batch pads to similar lengths
READ_BATCH_SIZE = 1000
STORE_BATCH_SIZE = 256
PROGRESS_EVERY = 1000


def load_embedder():
    """The FastEmbed model on CUDA. Fails loudly instead of silently running on the CPU."""
    onnxruntime.preload_dlls()  # CUDA and cuDNN DLLs from the nvidia-* pip packages in this venv
    if CUDA_PROVIDER not in onnxruntime.get_available_providers():
        raise RuntimeError(f"{CUDA_PROVIDER} not available; use .venv-gpu (onnxruntime-gpu), not the global Python")
    from fastembed import TextEmbedding

    embedder = TextEmbedding(model_name=MODEL, providers=[CUDA_PROVIDER])
    session = embedder.model.model  # the onnxruntime InferenceSession
    if session.get_providers()[0] != CUDA_PROVIDER:
        raise RuntimeError(f"onnxruntime fell back to {session.get_providers()}; the GPU is not used")
    return embedder


def load_chunks() -> list[dict]:
    return [chunk for batch in iter_chunk_batches(CHUNKS_PATH, READ_BATCH_SIZE) for chunk in batch]


def store(conn, chunks: list[dict], vectors: list) -> None:
    rows = [(chunk["chunk_id"], text_hash(chunk["text"]), vector) for chunk, vector in zip(chunks, vectors)]
    for start in range(0, len(rows), STORE_BATCH_SIZE):
        store_vectors(conn, VECTOR_TABLE, rows[start : start + STORE_BATCH_SIZE])


def main() -> None:
    parser = argparse.ArgumentParser(description=f"Embed chunks with {MODEL} on the GPU into {VECTOR_TABLE}")
    parser.add_argument("--limit", type=int, help="embed only this many chunks (quick check)")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be >= 1")

    chunks = load_chunks()
    wanted = {chunk["chunk_id"]: text_hash(chunk["text"]) for chunk in chunks}
    with postgres_connect(load_config()) as conn:
        in_postgres = postgres_chunk_count(conn)
        if in_postgres != len(chunks):
            raise RuntimeError(
                f"Postgres has {in_postgres} chunks but chunks.jsonl has {len(chunks)}; run ingest.py --ingest first"
            )
        ensure_vector_table(conn, VECTOR_TABLE, VECTOR_SIZE)
        stored = stored_vector_hashes(conn, VECTOR_TABLE)
        todo = [chunk for chunk in chunks if stored.get(chunk["chunk_id"]) != wanted[chunk["chunk_id"]]]
        todo.sort(key=lambda chunk: len(chunk["text"]))
        print(f"model: {MODEL} -> table {VECTOR_TABLE}")
        print(f"chunks: {len(chunks)}, already embedded: {len(chunks) - len(todo)}, left: {len(todo)}")
        if args.limit is not None:
            todo = todo[: args.limit]
        print(f"to embed this run: {len(todo)}")

        if todo:
            started = time.perf_counter()
            embedder = load_embedder()
            print(f"model loaded on {CUDA_PROVIDER} in {time.perf_counter() - started:.1f} s")
            started = time.perf_counter()
            for start in range(0, len(todo), PROGRESS_EVERY):
                batch = todo[start : start + PROGRESS_EVERY]
                vectors = list(embedder.embed([chunk["text"] for chunk in batch], batch_size=EMBED_BATCH_SIZE))
                if len(vectors) != len(batch) or len(vectors[0]) != VECTOR_SIZE:
                    raise RuntimeError("embedding count or size does not match")
                store(conn, batch, vectors)
                done = start + len(batch)
                elapsed = time.perf_counter() - started
                print(f"embedded {done} / {len(todo)} ({done / elapsed:.1f} chunks/s)")

        ensure_vector_index(conn, VECTOR_TABLE)
        print(f"vectors in {VECTOR_TABLE}: {vector_count(conn, VECTOR_TABLE)} (chunks.jsonl: {len(chunks)})")


if __name__ == "__main__":
    main()
