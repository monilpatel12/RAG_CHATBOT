"""Embed data/chunks.jsonl on the GPU into a separate Qdrant collection, to test another embedding model.

Since Dec 14 this collection is the default for the app (retrieve.py EMBEDDING = "qwen3").
Run it with the GPU venv, not the global Python:
  .venv-gpu\\Scripts\\python.exe pipeline\\embed_gpu.py --limit 64     quick check: GPU in use, speed
  .venv-gpu\\Scripts\\python.exe pipeline\\embed_gpu.py       everything (resumes; skips unchanged chunks)
Documents get no prefix. Queries need Qwen3's "Instruct: ...\\nQuery:" prefix, which retrieve.py adds.
"""

import argparse
import sys
import time
from pathlib import Path

import onnxruntime
from qdrant_client.models import Distance, PointIdsList, PointStruct, VectorParams

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # ingest.py is in the project root
from ingest import CHUNKS_PATH, iter_chunk_batches, load_config, point_id, qdrant_client, text_hash

MODEL = "Qwen/Qwen3-Embedding-0.6B"  # fp32 ONNX; the int8 "-Q" variant is meant for CPU, not CUDA
COLLECTION = "ircc_chunks_qwen3"
VECTOR_SIZE = 1024
CUDA_PROVIDER = "CUDAExecutionProvider"
EMBED_BATCH_SIZE = 16  # texts are sorted by length first, so a batch pads to similar lengths
READ_BATCH_SIZE = 1000
UPSERT_BATCH_SIZE = 256
SCROLL_PAGE_SIZE = 1000
DELETE_BATCH_SIZE = 1000
PROGRESS_EVERY = 1000
TEXT_HASH_KEY = "text_sha256"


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


def ensure_collection(client) -> None:
    if client.collection_exists(COLLECTION):
        size = client.get_collection(COLLECTION).config.params.vectors.size
        if size != VECTOR_SIZE:
            raise RuntimeError(f"{COLLECTION} has vector size {size}, expected {VECTOR_SIZE}; delete it first")
        return
    client.create_collection(COLLECTION, vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE))


def stored_hashes(client) -> dict[str, str]:
    found: dict[str, str] = {}
    offset = None
    while True:
        points, offset = client.scroll(
            COLLECTION, limit=SCROLL_PAGE_SIZE, offset=offset, with_payload=["chunk_id", TEXT_HASH_KEY]
        )
        for point in points:
            found[point.payload["chunk_id"]] = point.payload[TEXT_HASH_KEY]
        if offset is None:
            return found


def load_chunks() -> list[dict]:
    return [chunk for batch in iter_chunk_batches(CHUNKS_PATH, READ_BATCH_SIZE) for chunk in batch]


def upsert(client, chunks: list[dict], vectors: list) -> None:
    points = [
        PointStruct(
            id=point_id(chunk["chunk_id"]),
            vector=vector.tolist(),
            payload={"chunk_id": chunk["chunk_id"], TEXT_HASH_KEY: text_hash(chunk["text"])},
        )
        for chunk, vector in zip(chunks, vectors)
    ]
    for start in range(0, len(points), UPSERT_BATCH_SIZE):
        client.upsert(COLLECTION, points=points[start : start + UPSERT_BATCH_SIZE])


def delete_stale(client, chunk_ids: list[str]) -> None:
    for start in range(0, len(chunk_ids), DELETE_BATCH_SIZE):
        ids = [point_id(chunk_id) for chunk_id in chunk_ids[start : start + DELETE_BATCH_SIZE]]
        client.delete(COLLECTION, points_selector=PointIdsList(points=ids))


def main() -> None:
    parser = argparse.ArgumentParser(description=f"Embed chunks with {MODEL} on the GPU into {COLLECTION}")
    parser.add_argument("--limit", type=int, help="embed only this many chunks (quick check); no stale cleanup")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be >= 1")

    chunks = load_chunks()
    wanted = {chunk["chunk_id"]: text_hash(chunk["text"]) for chunk in chunks}
    client = qdrant_client(load_config())
    ensure_collection(client)
    stored = stored_hashes(client)
    todo = [chunk for chunk in chunks if stored.get(chunk["chunk_id"]) != wanted[chunk["chunk_id"]]]
    todo.sort(key=lambda chunk: len(chunk["text"]))
    print(f"model: {MODEL} -> collection {COLLECTION}")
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
            upsert(client, batch, vectors)
            done = start + len(batch)
            elapsed = time.perf_counter() - started
            print(f"embedded {done} / {len(todo)} ({done / elapsed:.1f} chunks/s)")

    if args.limit is None:
        stale = sorted(set(stored) - set(wanted))
        delete_stale(client, stale)
        print(f"stale points deleted: {len(stale)}")
    count = client.count(COLLECTION, exact=True).count
    print(f"points in {COLLECTION}: {count} (chunks.jsonl: {len(chunks)})")


if __name__ == "__main__":
    main()
