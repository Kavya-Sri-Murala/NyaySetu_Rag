# NyaySetu RAG Assistant

NyaySetu is a local document-grounded RAG assistant built using Python, Ollama, Qwen, embeddings, and Open WebUI.

## Purpose

This project answers questions only from uploaded domain-specific documents. If the question is outside the uploaded knowledge base, it gives a controlled refusal instead of hallucinating.

## Tech Stack

- Python
- Ollama
- Qwen2.5:3B as base model
- nomic-embed-text for embeddings
- Open WebUI
- PDF text extraction
- Chunking
- Vector similarity search
- RAG-based response generation

## Workflow

1. Add PDF documents into the `docs/` folder.
2. Run `ingest.py` to extract text, create chunks, and generate embeddings.
3. Run `nyaysetu.py` to ask questions.
4. The system retrieves relevant chunks and answers only if the question is supported by the uploaded documents.

## Setup

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt
