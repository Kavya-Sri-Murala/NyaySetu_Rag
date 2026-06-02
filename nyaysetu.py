import json
import math
import requests

STORE_PATH = "vector_store/store.json"

OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text:latest"
CHAT_MODEL = "nyaysetu:latest"

TOP_K = 4
MIN_SIMILARITY = 0.52

REFUSAL = "I don't have an answer to this question. Please ask something related to consumer complaints, consumer rights, defective products, service issues, or complaint filing."


def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))

    if norm_a == 0 or norm_b == 0:
        return 0

    return dot / (norm_a * norm_b)


def get_embedding(text):
    response = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={
            "model": EMBED_MODEL,
            "input": text,
        },
        timeout=120,
    )
    response.raise_for_status()
    data = response.json()
    return data["embeddings"][0]


def load_store():
    with open(STORE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def retrieve_chunks(question, store):
    query_embedding = get_embedding(question)

    scored = []

    for item in store:
        score = cosine_similarity(query_embedding, item["embedding"])
        scored.append(
            {
                "score": score,
                "source": item["source"],
                "chunk_id": item["chunk_id"],
                "text": item["text"],
            }
        )

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:TOP_K]


def is_question_supported(chunks):
    if not chunks:
        return False

    best_score = chunks[0]["score"]

    if best_score < MIN_SIMILARITY:
        return False

    return True


def ask_model(question, chunks):
    context_blocks = []

    for i, chunk in enumerate(chunks, start=1):
        context_blocks.append(
            f"Source {i}: {chunk['source']} | Chunk {chunk['chunk_id']} | Similarity {chunk['score']:.3f}\n{chunk['text']}"
        )

    context = "\n\n---\n\n".join(context_blocks)

    prompt = f"""
You are NyaySetu, a strict document-grounded RAG assistant.

You must answer ONLY from the retrieved context below.

If the answer is not clearly present in the retrieved context, output ONLY:
"{REFUSAL}"

Do not use outside knowledge.
Do not guess.
Do not add extra advice after refusing.
Do not invent laws, sections, deadlines, complaint authorities, compensation amounts, or procedures.

Retrieved context:
{context}

User question:
{question}

Answer using this format only if the context supports the answer:
1. Issue Classification
2. Why this may be a consumer grievance
3. Relevant Point from Uploaded Documents
4. Evidence/Documents Needed
5. Suggested Complaint Path
6. Draft Complaint Summary
7. When to Consult a Lawyer
8. Limitation

Always end supported answers with:
"This is general guidance, not legal advice."
"""

    response = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model": CHAT_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0,
                "top_p": 0.5,
                "repeat_penalty": 1.15,
            },
        },
        timeout=180,
    )

    response.raise_for_status()
    answer = response.json()["response"].strip()

    if REFUSAL in answer and answer.strip() != REFUSAL:
        return REFUSAL

    return answer


def main():
    print("NyaySetu RAG Assistant")
    print("Type 'exit' to stop.\n")

    store = load_store()

    while True:
        question = input("Ask NyaySetu: ").strip()

        if question.lower() in ["exit", "quit", "bye"]:
            break

        chunks = retrieve_chunks(question, store)

        print("\nTop retrieved chunks:")
        for chunk in chunks:
            print(
                f"- {chunk['source']} | chunk {chunk['chunk_id']} | score {chunk['score']:.3f}"
            )

        if not is_question_supported(chunks):
            print(f"\nNyaySetu: {REFUSAL}\n")
            continue

        answer = ask_model(question, chunks)
        print(f"\nNyaySetu:\n{answer}\n")


if __name__ == "__main__":
    main()
