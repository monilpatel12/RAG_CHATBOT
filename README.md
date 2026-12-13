# RAG Chatbot

Pipeline for scraping, parsing, chunking, and ingesting documents for retrieval-augmented generation.

## Layout

| Path | Purpose |
|------|---------|
| `scraper.py` | Fetch raw source material into `data/raw/` |
| `parse.py` | Normalize raw files into `data/clean/` |
| `chunk.py` | Split clean text into chunks → `data/chunks.jsonl` |
| `ingest.py` | Load chunks into your vector store |
| `eval/questions.json` | Evaluation questions |

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements.txt
cp .env.example .env     # then edit .env
```

## Pipeline

1. `python scraper.py`
2. `python parse.py`
3. `python chunk.py`
4. `python ingest.py`