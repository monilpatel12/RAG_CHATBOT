"""Rerank candidate chunks for a query with a local cross-encoder."""

import time

from ingest import check_onnx_provider, onnx_options

# Default; set_model() may override before loading (bge-reranker-base stays available via eval --rerank-model).
# judged eval Dec 14 (Step E, n=98): Answered@6 69 vs 60 without a reranker, 64 for bge-reranker-v2-m3 (6 s); ~0.6 s per query on the GPU
RERANK_MODEL = "BAAI/bge-reranker-base"
RERANK_THREADS = 8  # ONNX_DEVICE=cpu only; env ONNX_THREADS overrides it
RERANK_BATCH_SIZE = 16  # small batches keep RAM low

_model_name = RERANK_MODEL
_reranker = None


def _validate_model_name(name: str) -> None:
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    supported = [model["model"] for model in TextCrossEncoder.list_supported_models()]
    if name not in supported:
        raise ValueError(f"unknown rerank model {name!r}; supported: {', '.join(supported)}")


def set_model(name: str) -> None:
    """Choose the cross-encoder. Only allowed before the model is loaded."""
    global _model_name
    if _reranker is not None:
        raise RuntimeError(f"reranker already loaded ({_model_name}); set the model before first use")
    _validate_model_name(name)
    _model_name = name


def model_name() -> str:
    return _model_name


def _get_reranker():
    global _reranker
    if _reranker is None:
        options = onnx_options(RERANK_THREADS)  # device from ONNX_DEVICE, shared with the embedder
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        _validate_model_name(_model_name)
        model = TextCrossEncoder(model_name=_model_name, **options)
        check_onnx_provider(model, _model_name)
        _reranker = model
    return _reranker


def rerank(query: str, chunks: list[dict], top_k: int) -> list[dict]:
    """Return copies of the top_k chunks with "rerank_score" (raw logit), best first."""
    if not query or not query.strip():
        raise ValueError("query is empty")
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    if not chunks:
        return []

    texts = []
    for index, chunk in enumerate(chunks):
        if "text" not in chunk:
            raise KeyError(f"chunk {index} has no 'text' field")
        texts.append(chunk["text"])

    scores = list(_get_reranker().rerank(query.strip(), texts, batch_size=RERANK_BATCH_SIZE))
    if len(scores) != len(chunks):
        raise RuntimeError("rerank score count does not match chunks")

    scored = [{**chunk, "rerank_score": float(score)} for chunk, score in zip(chunks, scores)]
    scored.sort(key=lambda chunk: chunk["rerank_score"], reverse=True)
    return scored[:top_k]


def _smoke_test() -> None:
    query = "How do I extend my study permit?"
    chunks = [
        {
            "chunk_id": "study",
            "text": "Extend your study permit. To keep studying in Canada, apply to extend "
            "your study permit at least 30 days before it expires.",
        },
        {
            "chunk_id": "visitor",
            "text": "Visitor visa. A visitor visa lets you travel to Canada as a tourist "
            "or to visit family for up to six months.",
        },
        {
            "chunk_id": "citizenship",
            "text": "Citizenship test. Adults aged 18 to 54 must pass a test on the rights "
            "and responsibilities of Canadian citizens.",
        },
    ]
    started = time.perf_counter()
    results = rerank(query, chunks, top_k=len(chunks))
    elapsed = time.perf_counter() - started

    print(f"query: {query}")
    for rank, chunk in enumerate(results, start=1):
        print(f"{rank}. {chunk['chunk_id']}: {chunk['rerank_score']:.4f}")
    print(f"time: {elapsed:.2f}s (includes model load)")
    assert results[0]["chunk_id"] == "study", "study-permit passage did not rank first"
    print("PASS")


if __name__ == "__main__":
    _smoke_test()
