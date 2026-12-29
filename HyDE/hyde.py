import os
import sys
import time
from pathlib import Path
import faiss
import numpy as np
import requests
from dotenv import load_dotenv
from fastembed import TextEmbedding

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
DATA_DIR = BASE_DIR / "data" / "seed"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


def ask_groq(system: str, prompt: str, temperature: float = 0.2) -> str:
    if not GROQ_API_KEY:
        raise ValueError("Set GROQ_API_KEY in .env before running.")
    payload = {
        "model": GROQ_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": 800,
    }
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
    res = requests.post(GROQ_URL, json=payload, headers=headers, timeout=60)
    res.raise_for_status()
    return (res.json()["choices"][0]["message"].get("content") or "").strip()


def load_chunks(folder: Path, max_words: int = 120, overlap: int = 25) -> list[dict]:
    records = []
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in {".md", ".txt"}:
            words = path.read_text(encoding="utf-8", errors="ignore").split()
            start = 0
            idx = 0
            while start < len(words):
                end = min(start + max_words, len(words))
                records.append({"source": path.name, "chunk": idx, "text": " ".join(words[start:end])})
                if end == len(words):
                    break
                start = max(end - overlap, start + 1)
                idx += 1
    return records


def build_index(records: list[dict], embedder: TextEmbedding) -> faiss.IndexFlatIP:
    vecs = np.ascontiguousarray(list(embedder.embed([r["text"] for r in records])), dtype=np.float32)
    faiss.normalize_L2(vecs)
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    return index


def draft_hypothetical_answer(query: str) -> str:
    system = (
        "Write a short 3 to 4 sentence excerpt that reads like real engineering "
        "documentation answering the question. Do not say it is made up."
    )
    return ask_groq(system, query, temperature=0.3)


def retrieve_with_draft(draft: str, records: list[dict], index: faiss.IndexFlatIP, embedder: TextEmbedding, top_k: int = 3):
    q_vec = np.ascontiguousarray(list(embedder.embed([draft])), dtype=np.float32)
    faiss.normalize_L2(q_vec)
    scores, ids = index.search(q_vec, min(top_k, len(records)))
    return [(records[int(i)], float(s)) for s, i in zip(scores[0], ids[0]) if i >= 0]


def answer_from_hits(query: str, hits: list[tuple[dict, float]]) -> str:
    context = "\n\n".join(f"[{r['source']}] {r['text']}" for r, _ in hits)
    system = (
        "Answer strictly from the real context below. Cite filenames in brackets. "
        "Ignore any outside assumptions."
    )
    return ask_groq(system, f"Context:\n{context}\n\nQuestion: {query}")


def main() -> None:
    query = " ".join(sys.argv[1:]).strip() or "What RAG projects and results are documented?"
    start = time.perf_counter()

    records = load_chunks(DATA_DIR)
    embedder = TextEmbedding(model_name=EMBED_MODEL)
    index = build_index(records, embedder)
    draft = draft_hypothetical_answer(query)
    hits = retrieve_with_draft(draft, records, index, embedder, top_k=3)
    answer = answer_from_hits(query, hits)

    print(f"Query: {query}\n")
    print("Hypothetical Draft (search only):")
    print(draft)
    print("\nFinal Grounded Answer:")
    print(answer)
    print("\nMatched Real Chunks:")
    for rec, score in hits:
        print(f"- {rec['source']} (chunk {rec['chunk']}, score={score:.3f})")
    print(f"\nTime: {(time.perf_counter() - start) * 1000:.0f} ms")


if __name__ == "__main__":
    main()
