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


def log_step(step: str, name: str, detail: str, ms: float | None = None) -> None:
    suffix = f" ({ms:.0f} ms)" if ms is not None else ""
    print(f"[{step}] {name:<16} | {detail}{suffix}", flush=True)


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


def load_documents(folder: Path) -> tuple[list[dict], int]:
    records = []
    file_count = 0
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in {".md", ".txt"}:
            file_count += 1
            text = path.read_text(encoding="utf-8", errors="ignore")
            for idx, piece in enumerate(chunk_words(text)):
                records.append({"source": path.name, "chunk": idx, "text": piece})
    return records, file_count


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


def ask_llm(query: str, hits: list[tuple[dict, float]]) -> tuple[str, dict, int]:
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
    for attempt in range(4):
        response = requests.post(GROQ_URL, json=payload, headers=headers, timeout=60)
        if response.status_code == 429 and attempt < 3:
            time.sleep(float(response.headers.get("retry-after", 4)))
            continue
        response.raise_for_status()
        data = response.json()
        text = (data["choices"][0]["message"].get("content") or "").strip()
        return text, data.get("usage", {}), len(context)
    return "", {}, len(context)


def main() -> None:
    query = " ".join(sys.argv[1:]).strip() or "What services and pricing bands are offered?"
    total_start = time.perf_counter()

    print(f"Naive RAG Run | query=\"{query}\"\n", flush=True)

    t0 = time.perf_counter()
    records, file_count = load_documents(DATA_DIR)
    log_step("1/4", "load_documents", f"source=data/seed | files={file_count} -> chunks={len(records)}", (time.perf_counter() - t0) * 1000)

    t0 = time.perf_counter()
    embedder = TextEmbedding(model_name=EMBED_MODEL)
    index = build_index(records, embedder)
    log_step("2/4", "build_index", f"model={EMBED_MODEL} | dim={index.d} vectors={index.ntotal}", (time.perf_counter() - t0) * 1000)

    t0 = time.perf_counter()
    hits = retrieve(query, records, index, embedder, top_k=3)
    hit_summary = ", ".join(f"{r['source']}#{r['chunk']}:{s:.3f}" for r, s in hits)
    log_step("3/4", "retrieve", f"expect=top 3 semantic matches -> {hit_summary}", (time.perf_counter() - t0) * 1000)

    t0 = time.perf_counter()
    answer, usage, ctx_chars = ask_llm(query, hits)
    in_tok = int(usage.get("prompt_tokens", 0))
    out_tok = int(usage.get("completion_tokens", 0))
    log_step("4/4", "llm_generate", f"model={GROQ_MODEL} | ctx={ctx_chars} chars -> tokens={in_tok}+{out_tok}={in_tok + out_tok}", (time.perf_counter() - t0) * 1000)

    total_ms = (time.perf_counter() - total_start) * 1000
    print("\n--- Answer ---")
    print(answer)
    print("\n--- Evidence & Metrics ---")
    for rec, score in hits:
        print(f"- {rec['source']} (chunk {rec['chunk']}, score={score:.3f})")
    print(f"Total: {total_ms:.0f} ms | Indexed: {len(records)} chunks | Tokens: {in_tok + out_tok} | Status: OK")


if __name__ == "__main__":
    main()
