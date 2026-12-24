# Hugging Face Docker Space: the Streamlit app on the free CPU hardware.
# Secrets (DATABASE_URL, NVIDIA_API_KEY, GEMINI_API_KEY) are set in the Space settings and arrive as
# environment variables at run time; they are never written into the image (.dockerignore keeps .env out).
FROM python:3.11-slim

# Spaces run the container as user 1000. The free CPU hardware has 2 vCPUs, hence ONNX_THREADS=2.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    ONNX_DEVICE=cpu \
    ONNX_THREADS=2 \
    FASTEMBED_CACHE_PATH=/home/user/models
WORKDIR /home/user/app

COPY --chown=user requirements-space.txt .
RUN pip install --no-cache-dir --user -r requirements-space.txt

# Download the embedder and the reranker (about 3.4 GB) into the image, so a cold start does not fetch them.
# Keep in step with retrieve.py EMBEDDINGS["qwen3"]["model"] and rerank.py RERANK_MODEL.
RUN python -c "from fastembed import TextEmbedding; from fastembed.rerank.cross_encoder import TextCrossEncoder; TextEmbedding('Qwen/Qwen3-Embedding-0.6B', lazy_load=True); TextCrossEncoder('BAAI/bge-reranker-base', lazy_load=True)"

COPY --chown=user . .

EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true", "--browser.gatherUsageStats=false"]
