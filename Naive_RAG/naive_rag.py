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

SYSTEM_PROMPT = (
    "Answer the question strictly using the provided context. "
    "Cite source filenames in brackets like [01_profile_and_skills.md]. "
    "If the context does not contain the answer, say you do not have enough information."
)


def chunk_words(text: str, max_words: int = 120, overlap: int = 25) -> list[str]:
    words = text.split()
    if not words:
        return []
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + max_words, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = max(end - overlap, start + 1)
    return chunks


def load_documents(folder: Path) -> list[dict]:
    records = []
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in {".md", ".txt"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
            for idx, piece in enumerate(chunk_words(text)):
                records.append({"source": path.name, "chunk": idx, "text": piece})
    return records


def build_index(records: list[dict], embedder: TextEmbedding) -> faiss.IndexFlatIP:
    vectors = np.ascontiguousarray(
        list(embedder.embed([r["text"] for r in records])),
        dtype=np.float32,
    )
    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def retrieve(
    query: str,
    records: list[dict],
    index: faiss.IndexFlatIP,
    embedder: TextEmbedding,
    top_k: int = 3,
) -> list[tuple[dict, float]]:
    q_vec = np.ascontiguousarray(list(embedder.embed([query])), dtype=np.float32)
    faiss.normalize_L2(q_vec)
    scores, ids = index.search(q_vec, min(top_k, len(records)))
    return [(records[int(i)], float(s)) for s, i in zip(scores[0], ids[0]) if i >= 0]


def ask_llm(query: str, hits: list[tuple[dict, float]]) -> str:
    if not GROQ_API_KEY:
        raise ValueError("Set GROQ_API_KEY in .env before running.")
    context = "\n\n".join(f"[{rec['source']}] {rec['text']}" for rec, _ in hits)
    payload = {
        "model": GROQ_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
        ],
        "temperature": 0.2,
        "max_tokens": 800,
    }
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
    response = requests.post(GROQ_URL, json=payload, headers=headers, timeout=60)
    response.raise_for_status()
    return (response.json()["choices"][0]["message"].get("content") or "").strip()


def main() -> None:
    query = " ".join(sys.argv[1:]).strip() or "What services and pricing bands are offered?"
    start = time.perf_counter()

    records = load_documents(DATA_DIR)
    embedder = TextEmbedding(model_name=EMBED_MODEL)
    index = build_index(records, embedder)
    hits = retrieve(query, records, index, embedder, top_k=3)
    answer = ask_llm(query, hits)

    elapsed_ms = (time.perf_counter() - start) * 1000
    print(f"Query: {query}\n")
    print("Answer:")
    print(answer)
    print("\nMatched Chunks:")
    for rec, score in hits:
        print(f"- {rec['source']} (chunk {rec['chunk']}, score={score:.3f})")
    print(f"\nTime: {elapsed_ms:.0f} ms | Chunks indexed: {len(records)}")


if __name__ == "__main__":
    main()
