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


def log_step(step: str, name: str, detail: str, ms: float | None = None) -> None:
    suffix = f" ({ms:.0f} ms)" if ms is not None else ""
    print(f"[{step}] {name:<16} | {detail}{suffix}", flush=True)


def ask_groq(system: str, prompt: str, temperature: float = 0.1) -> tuple[str, int]:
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
    for attempt in range(4):
        res = requests.post(GROQ_URL, json=payload, headers=headers, timeout=60)
        if res.status_code == 429 and attempt < 3:
            time.sleep(float(res.headers.get("retry-after", 4)))
            continue
        res.raise_for_status()
        data = res.json()
        text = (data["choices"][0]["message"].get("content") or "").strip()
        return text, int(data.get("usage", {}).get("total_tokens", 0))
    return "", 0


def load_chunks(folder: Path, max_words: int = 120, overlap: int = 25) -> list[dict]:
    records = []
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in {".md", ".txt"}:
            words = path.read_text(encoding="utf-8", errors="ignore").split()
            start = 0
            while start < len(words):
                end = min(start + max_words, len(words))
                records.append({"source": path.name, "text": " ".join(words[start:end])})
                if end == len(words):
                    break
                start = max(end - overlap, start + 1)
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


def grade_chunks(query: str, hits: list[tuple[dict, float]]) -> tuple[str, int]:
    joined = "\n\n".join(f"[{r['source']}] {r['text']}" for r, _ in hits)
    system = (
        "Check whether the local chunks contain enough substance to actually answer the question. "
        "A passing keyword mention is NOT enough. "
        "Reply with exactly one word: CORRECT, AMBIGUOUS, or INCORRECT."
    )
    verdict, tokens = ask_groq(system, f"Question: {query}\n\nChunks:\n{joined}")
    upper = verdict.upper()
    for label in ("CORRECT", "AMBIGUOUS", "INCORRECT"):
        if label in upper:
            return label, tokens
    return "AMBIGUOUS", tokens


def search_web(query: str, max_results: int = 3) -> list[dict]:
    results = []
    try:
        with DDGS() as ddgs:
            for item in ddgs.text(query, max_results=max_results):
                results.append(
                    {
                        "source": item.get("href", "web"),
                        "text": f"{item.get('title', '')} — {item.get('body', '')}",
                    }
                )
    except Exception:
        return []
    return results


def generate_answer(query: str, verdict: str, local_hits: list[tuple[dict, float]], web_hits: list[dict]) -> tuple[str, int]:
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
    total_start = time.perf_counter()

    print(f"Corrective RAG Run | query=\"{query}\"\n", flush=True)

    t0 = time.perf_counter()
    records = load_chunks(DATA_DIR)
    local_hits = search_local(query, records)
    local_summary = ", ".join(f"{r['source']}:{s:.3f}" for r, s in local_hits)
    log_step("1/4", "local_search", f"chunks={len(records)} expect=top 3 -> {local_summary}", (time.perf_counter() - t0) * 1000)

    t0 = time.perf_counter()
    verdict, grade_tok = grade_chunks(query, local_hits)
    log_step("2/4", "grade_chunks", f"expect=CORRECT|AMBIGUOUS|INCORRECT -> verdict={verdict} tokens={grade_tok}", (time.perf_counter() - t0) * 1000)

    t0 = time.perf_counter()
    if verdict != "CORRECT":
        web_hits = search_web(query)
        log_step("3/4", "web_fallback", f"source=DuckDuckGo query=\"{query}\" -> results={len(web_hits)}", (time.perf_counter() - t0) * 1000)
    else:
        web_hits = []
        log_step("3/4", "web_fallback", "skipped (local evidence graded CORRECT)", 0.0)

    t0 = time.perf_counter()
    answer, ans_tok = generate_answer(query, verdict, local_hits, web_hits)
    log_step("4/4", "llm_generate", f"model={GROQ_MODEL} | verdict={verdict} -> tokens={ans_tok}", (time.perf_counter() - t0) * 1000)

    total_ms = (time.perf_counter() - total_start) * 1000
    print("\n--- Answer ---")
    print(answer)
    print("\n--- Evidence & Metrics ---")
    for rec, score in local_hits:
        print(f"- [local] {rec['source']} (score={score:.3f})")
    for item in web_hits:
        print(f"- [web] {item['source']}")
    print(f"Total: {total_ms:.0f} ms | Verdict: {verdict} | Tokens: {grade_tok + ans_tok} | Status: OK")


if __name__ == "__main__":
    main()
