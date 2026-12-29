import os
import sys
import time
from pathlib import Path
import faiss
import numpy as np
import requests
from ddgs import DDGS
from dotenv import load_dotenv
from fastembed import TextEmbedding

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
DATA_DIR = BASE_DIR / "data" / "seed"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


def ask_groq(system: str, prompt: str, temperature: float = 0.1) -> str:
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
                records.append({"source": path.name, "text": " ".join(words[start:end])})
                if end == len(words):
                    break
                start = max(end - overlap, start + 1)
                idx += 1
    return records


def search_local(query: str, records: list[dict], top_k: int = 3) -> list[tuple[dict, float]]:
    embedder = TextEmbedding(model_name=EMBED_MODEL)
    vecs = np.ascontiguousarray(list(embedder.embed([r["text"] for r in records])), dtype=np.float32)
    faiss.normalize_L2(vecs)
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    q_vec = np.ascontiguousarray(list(embedder.embed([query])), dtype=np.float32)
    faiss.normalize_L2(q_vec)
    scores, ids = index.search(q_vec, min(top_k, len(records)))
    return [(records[int(i)], float(s)) for s, i in zip(scores[0], ids[0]) if i >= 0]


def grade_chunks(query: str, hits: list[tuple[dict, float]]) -> str:
    joined = "\n\n".join(f"[{r['source']}] {r['text']}" for r, _ in hits)
    system = (
        "Check whether the local chunks answer the user question. "
        "Reply with exactly one word: CORRECT, AMBIGUOUS, or INCORRECT."
    )
    verdict = ask_groq(system, f"Question: {query}\n\nChunks:\n{joined}").upper()
    for label in ("CORRECT", "AMBIGUOUS", "INCORRECT"):
        if label in verdict:
            return label
    return "AMBIGUOUS"


def search_web(query: str, max_results: int = 3) -> list[dict]:
    results = []
    with DDGS() as ddgs:
        for item in ddgs.text(query, max_results=max_results):
            results.append(
                {
                    "source": item.get("href", "web"),
                    "text": f"{item.get('title', '')} — {item.get('body', '')}",
                }
            )
    return results


def generate_answer(query: str, verdict: str, local_hits: list[tuple[dict, float]], web_hits: list[dict]) -> str:
    parts = []
    if verdict in ("CORRECT", "AMBIGUOUS"):
        parts.extend(f"[local: {r['source']}] {r['text']}" for r, _ in local_hits)
    if verdict in ("INCORRECT", "AMBIGUOUS"):
        parts.extend(f"[web: {w['source']}] {w['text']}" for w in web_hits)
    context = "\n\n".join(parts)
    system = "Answer clearly using only the provided evidence and cite local files or web URLs."
    return ask_groq(system, f"Evidence:\n{context}\n\nQuestion: {query}")


def main() -> None:
    query = " ".join(sys.argv[1:]).strip() or "What is Model Context Protocol (MCP) in AI agents?"
    start = time.perf_counter()

    records = load_chunks(DATA_DIR)
    local_hits = search_local(query, records)
    verdict = grade_chunks(query, local_hits)
    web_hits = search_web(query) if verdict != "CORRECT" else []
    answer = generate_answer(query, verdict, local_hits, web_hits)

    print(f"Query: {query}")
    print(f"Grader Verdict: {verdict}\n")
    print("Answer:")
    print(answer)
    print("\nLocal Chunks Checked:")
    for rec, score in local_hits:
        print(f"- {rec['source']} (score={score:.3f})")
    if web_hits:
        print("\nWeb Fallback Sources:")
        for item in web_hits:
            print(f"- {item['source']}")
    print(f"\nTime: {(time.perf_counter() - start) * 1000:.0f} ms")


if __name__ == "__main__":
    main()
