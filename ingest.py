import os
import json
import re
import time
import requests
from pypdf import PdfReader

DOCS_DIR = "docs"
STORE_PATH = "vector_store/store.json"

OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text:latest"


def clean_text(text):
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_pdf_text(pdf_path):
    reader = PdfReader(pdf_path)
    pages = []

    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        text = clean_text(text)

        if text:
            pages.append(f"[Page {i + 1}] {text}")

    return "\n".join(pages)


def chunk_text(text, chunk_size=350, overlap=70):
    words = text.split()
    chunks = []
    start = 0
    chunk_id = 0

    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])

        if len(chunk.strip()) > 80:
            chunks.append({
                "chunk_id": chunk_id,
                "text": chunk
            })
            chunk_id += 1

        start += chunk_size - overlap

    return chunks


def get_embedding(text):
    text = text[:6000]

    response = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={
            "model": EMBED_MODEL,
            "input": text
        },
        timeout=120
    )

    if response.status_code != 200:
        print("Embedding error response:")
        print(response.text)
        response.raise_for_status()

    data = response.json()
    return data["embeddings"][0]


def main():
    all_items = []

    pdf_files = [
        file for file in os.listdir(DOCS_DIR)
        if file.lower().endswith(".pdf")
    ]

    if not pdf_files:
        print("No PDFs found in docs folder.")
        return

    for pdf_file in pdf_files:
        pdf_path = os.path.join(DOCS_DIR, pdf_file)
        print(f"Reading: {pdf_file}")

        text = extract_pdf_text(pdf_path)
        chunks = chunk_text(text)

        print(f"Created {len(chunks)} chunks from {pdf_file}")

        for chunk in chunks:
            print(f"Embedding chunk {chunk['chunk_id']} from {pdf_file}")

            try:
                embedding = get_embedding(chunk["text"])
            except Exception as e:
                print(f"Skipped chunk {chunk['chunk_id']} due to error: {e}")
                continue

            all_items.append({
                "source": pdf_file,
                "chunk_id": chunk["chunk_id"],
                "text": chunk["text"],
                "embedding": embedding
            })

            time.sleep(0.1)

    os.makedirs("vector_store", exist_ok=True)

    with open(STORE_PATH, "w", encoding="utf-8") as f:
        json.dump(all_items, f, ensure_ascii=False)

    print(f"Done. Stored {len(all_items)} chunks in {STORE_PATH}")


if __name__ == "__main__":
    main()
