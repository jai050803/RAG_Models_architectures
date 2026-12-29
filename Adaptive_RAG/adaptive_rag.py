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


def ask_groq(system: str, prompt: str) -> tuple[str, int]:
    if not GROQ_API_KEY:
        raise ValueError("Set GROQ_API_KEY in .env before running.")
    payload = {
        "model": GROQ_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
        "max_tokens": 700,
    }
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
    res = requests.post(GROQ_URL, json=payload, headers=headers, timeout=60)
    res.raise_for_status()
    data = res.json()
    text = (data["choices"][0]["message"].get("content") or "").strip()
    tokens = int(data.get("usage", {}).get("total_tokens", 0))
    return text, tokens


def load_store(folder: Path):
    records = []
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in {".md", ".txt"}:
            words = path.read_text(encoding="utf-8", errors="ignore").split()
            start = 0
            while start < len(words):
                end = min(start + 120, len(words))
                records.append({"source": path.name, "text": " ".join(words[start:end])})
                if end == len(words):
                    break
                start = max(end - 25, start + 1)
    embedder = TextEmbedding(model_name=EMBED_MODEL)
    vecs = np.ascontiguousarray(list(embedder.embed([r["text"] for r in records])), dtype=np.float32)
    faiss.normalize_L2(vecs)
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    return records, embedder, index


def search_once(query: str, records: list[dict], embedder: TextEmbedding, index: faiss.IndexFlatIP, top_k: int = 3):
    q_vec = np.ascontiguousarray(list(embedder.embed([query])), dtype=np.float32)
    faiss.normalize_L2(q_vec)
    scores, ids = index.search(q_vec, min(top_k, len(records)))
    return [(records[int(i)], float(s)) for s, i in zip(scores[0], ids[0]) if i >= 0]


def classify_query(query: str) -> tuple[str, int]:
    system = (
        "Classify the question difficulty for a company knowledge base. "
        "Reply with one word only:\n"
        "SIMPLE = general knowledge, no doc lookup needed\n"
        "MODERATE = needs one document lookup\n"
        "COMPLEX = multi-part question comparing multiple docs or trade-offs"
    )
    label, tokens = ask_groq(system, query)
    upper = label.upper()
    for route in ("SIMPLE", "MODERATE", "COMPLEX"):
        if route in upper:
            return route, tokens
    return "MODERATE", tokens


def main() -> None:
    query = " ".join(sys.argv[1:]).strip() or "Compare the e-commerce RAG project results with the pricing bands and brand voice rules."
    start = time.perf_counter()
    total_tokens = 0

    route, router_tokens = classify_query(query)
    total_tokens += router_tokens
    sources = []

    if route == "SIMPLE":
        answer, ans_tokens = ask_groq("Answer clearly and concisely.", query)
        total_tokens += ans_tokens
    elif route == "MODERATE":
        records, embedder, index = load_store(DATA_DIR)
        hits = search_once(query, records, embedder, index, top_k=3)
        sources = [r["source"] for r, _ in hits]
        context = "\n\n".join(f"[{r['source']}] {r['text']}" for r, _ in hits)
        answer, ans_tokens = ask_groq("Answer strictly using the context and cite filenames.", f"{context}\n\nQuestion: {query}")
        total_tokens += ans_tokens
    else:
        records, embedder, index = load_store(DATA_DIR)
        sub_raw, split_tokens = ask_groq(
            "Split this complex question into 2 short search queries, one per line. Return only the 2 lines.",
            query,
        )
        total_tokens += split_tokens
        sub_queries = [line.strip("- 123.") for line in sub_raw.splitlines() if line.strip()][:2]
        seen = {}
        for sq in sub_queries:
            for rec, score in search_once(sq, records, embedder, index, top_k=2):
                seen[rec["text"][:60]] = (rec, score)
        sources = sorted({rec["source"] for rec, _ in seen.values()})
        context = "\n\n".join(f"[{rec['source']}] {rec['text']}" for rec, _ in seen.values())
        answer, ans_tokens = ask_groq("Synthesize a clear cited answer using all context.", f"{context}\n\nQuestion: {query}")
        total_tokens += ans_tokens

    print(f"Query: {query}")
    print(f"Route Chosen: {route}\n")
    print("Answer:")
    print(answer)
    if sources:
        print(f"\nSources Used: {', '.join(sources)}")
    print(f"Total Tokens: {total_tokens} | Time: {(time.perf_counter() - start) * 1000:.0f} ms")


if __name__ == "__main__":
    main()
