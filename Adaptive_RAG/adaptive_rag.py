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


def log_step(step: str, name: str, detail: str, ms: float | None = None) -> None:
    suffix = f" ({ms:.0f} ms)" if ms is not None else ""
    print(f"[{step}] {name:<16} | {detail}{suffix}", flush=True)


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
    for attempt in range(4):
        res = requests.post(GROQ_URL, json=payload, headers=headers, timeout=60)
        if res.status_code == 429 and attempt < 3:
            wait = float(res.headers.get("retry-after", 4))
            log_step("retry", "rate_limit", f"HTTP 429 -> waiting {wait:.1f}s (attempt {attempt + 1}/3)")
            time.sleep(wait)
            continue
        res.raise_for_status()
        data = res.json()
        text = (data["choices"][0]["message"].get("content") or "").strip()
        return text, int(data.get("usage", {}).get("total_tokens", 0))
    return "", 0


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
    total_start = time.perf_counter()
    total_tokens = 0
    sources = []

    print(f"Adaptive RAG Run | query=\"{query}\"\n", flush=True)

    t0 = time.perf_counter()
    route, router_tokens = classify_query(query)
    total_tokens += router_tokens
    log_step("1/3", "classify_query", f"expect=SIMPLE|MODERATE|COMPLEX -> route={route} tokens={router_tokens}", (time.perf_counter() - t0) * 1000)

    if route == "SIMPLE":
        log_step("2/3", "retrieve", "skipped (SIMPLE route needs zero retrieval)", 0.0)
        t0 = time.perf_counter()
        answer, ans_tokens = ask_groq("Answer clearly and concisely.", query)
        total_tokens += ans_tokens
        log_step("3/3", "llm_generate", f"model={GROQ_MODEL} -> tokens={ans_tokens}", (time.perf_counter() - t0) * 1000)
    elif route == "MODERATE":
        t0 = time.perf_counter()
        records, embedder, index = load_store(DATA_DIR)
        hits = search_once(query, records, embedder, index, top_k=3)
        sources = [r["source"] for r, _ in hits]
        hit_summary = ", ".join(f"{r['source']}:{s:.3f}" for r, s in hits)
        log_step("2/3", "retrieve_once", f"chunks={len(records)} -> {hit_summary}", (time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        context = "\n\n".join(f"[{r['source']}] {r['text']}" for r, _ in hits)
        answer, ans_tokens = ask_groq("Answer strictly using the context and cite filenames.", f"{context}\n\nQuestion: {query}")
        total_tokens += ans_tokens
        log_step("3/3", "llm_generate", f"model={GROQ_MODEL} -> tokens={ans_tokens}", (time.perf_counter() - t0) * 1000)
    else:
        t0 = time.perf_counter()
        records, embedder, index = load_store(DATA_DIR)
        sub_raw, split_tokens = ask_groq(
            "Split this complex question into 2 short search queries, one per line. Return only the 2 lines.",
            query,
        )
        total_tokens += split_tokens
        sub_queries = [line.strip("- 123.") for line in sub_raw.splitlines() if line.strip()][:2]
        seen = {}
        for sq in sub_queries:
            hits = search_once(sq, records, embedder, index, top_k=2)
            sub_summary = ", ".join(f"{r['source']}:{s:.3f}" for r, s in hits)
            log_step("2/3", "sub_search", f"query=\"{sq}\" -> {sub_summary}")
            for rec, score in hits:
                seen[rec["text"][:60]] = (rec, score)
        sources = sorted({rec["source"] for rec, _ in seen.values()})
        log_step("2/3", "dedup_merge", f"unique_chunks={len(seen)} sources={', '.join(sources)}", (time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        context = "\n\n".join(f"[{rec['source']}] {rec['text']}" for rec, _ in seen.values())
        answer, ans_tokens = ask_groq("Synthesize a clear cited answer using all context.", f"{context}\n\nQuestion: {query}")
        total_tokens += ans_tokens
        log_step("3/3", "llm_generate", f"model={GROQ_MODEL} -> tokens={ans_tokens}", (time.perf_counter() - t0) * 1000)

    total_ms = (time.perf_counter() - total_start) * 1000
    print("\n--- Answer ---")
    print(answer)
    print("\n--- Evidence & Metrics ---")
    print(f"Route: {route} | Sources: {', '.join(sources) if sources else 'none (direct LLM)'}")
    print(f"Total: {total_ms:.0f} ms | Tokens: {total_tokens} | Status: OK")


if __name__ == "__main__":
    main()
