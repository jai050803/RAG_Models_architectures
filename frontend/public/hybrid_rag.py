import json
import os
import sys
import time
from pathlib import Path
import faiss
import networkx as nx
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
        "max_tokens": 900,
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


def vector_search(query: str, records: list[dict], top_k: int = 3) -> list[tuple[dict, float]]:
    embedder = TextEmbedding(model_name=EMBED_MODEL)
    vecs = np.ascontiguousarray(list(embedder.embed([r["text"] for r in records])), dtype=np.float32)
    faiss.normalize_L2(vecs)
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    q_vec = np.ascontiguousarray(list(embedder.embed([query])), dtype=np.float32)
    faiss.normalize_L2(q_vec)
    scores, ids = index.search(q_vec, min(top_k, len(records)))
    return [(records[int(i)], float(s)) for s, i in zip(scores[0], ids[0]) if i >= 0]


def build_graph(folder: Path) -> tuple[nx.DiGraph, int]:
    graph = nx.DiGraph()
    total_tokens = 0
    system = 'Extract 4 key facts as a raw JSON array of objects with keys "subject", "relation", "object".'
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in {".md", ".txt"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
            raw, tokens = ask_groq(system, f"Document ({path.name}):\n{text[:2000]}")
            total_tokens += tokens
            cleaned = raw.strip().strip("`").removeprefix("json").strip()
            try:
                for item in json.loads(cleaned):
                    if isinstance(item, dict) and {"subject", "relation", "object"} <= item.keys():
                        graph.add_edge(
                            str(item["subject"]).strip(),
                            str(item["object"]).strip(),
                            relation=str(item["relation"]).strip(),
                            source=path.name,
                        )
            except Exception:
                continue
    return graph, total_tokens


def graph_search(graph: nx.DiGraph, query: str) -> list[str]:
    words = [w.lower().strip("?,.") for w in query.split() if len(w) > 2]
    matches = []
    for u, v, data in graph.edges(data=True):
        edge_text = f"{u} {data['relation']} {v}".lower()
        if any(word in edge_text for word in words):
            matches.append(f"{u} --[{data['relation']}]--> {v} ({data['source']})")
    return matches[:10]


def fuse_and_answer(query: str, vector_hits: list[tuple[dict, float]], graph_hits: list[str]) -> tuple[str, int]:
    vec_context = "\n\n".join(f"[{r['source']}] {r['text']}" for r, _ in vector_hits)
    graph_context = "\n".join(f"- {g}" for g in graph_hits) or "No direct graph links matched."
    system = "Combine BOTH vector passages and graph relationships to write a concise, cited answer."
    prompt = f"Context 1 (Vector Passages):\n{vec_context}\n\nContext 2 (Graph Links):\n{graph_context}\n\nQuestion: {query}"
    return ask_groq(system, prompt)


def main() -> None:
    query = " ".join(sys.argv[1:]).strip() or "Which case study metrics and connected skills support a RAG audit proposal?"
    total_start = time.perf_counter()

    print(f"Hybrid RAG Run | query=\"{query}\"\n", flush=True)

    t0 = time.perf_counter()
    records = load_chunks(DATA_DIR)
    vec_hits = vector_search(query, records)
    vec_summary = ", ".join(f"{r['source']}:{s:.3f}" for r, s in vec_hits)
    log_step("1/4", "vector_search", f"chunks={len(records)} -> {vec_summary}", (time.perf_counter() - t0) * 1000)

    t0 = time.perf_counter()
    graph, build_tok = build_graph(DATA_DIR)
    log_step("2/4", "build_graph", f"nodes={graph.number_of_nodes()} edges={graph.number_of_edges()} tokens={build_tok}", (time.perf_counter() - t0) * 1000)

    t0 = time.perf_counter()
    g_hits = graph_search(graph, query)
    log_step("3/4", "graph_search", f"expect=linked entities -> matched_links={len(g_hits)}", (time.perf_counter() - t0) * 1000)

    t0 = time.perf_counter()
    answer, ans_tok = fuse_and_answer(query, vec_hits, g_hits)
    log_step("4/4", "fuse_generate", f"context=vector({len(vec_hits)})+graph({len(g_hits)}) -> tokens={ans_tok}", (time.perf_counter() - t0) * 1000)

    total_ms = (time.perf_counter() - total_start) * 1000
    print("\n--- Answer ---")
    print(answer)
    print("\n--- Evidence & Metrics ---")
    for rec, score in vec_hits:
        print(f"- [vector] {rec['source']} (score={score:.3f})")
    for link in g_hits[:6]:
        print(f"- [graph]  {link}")
    print(f"Total: {total_ms:.0f} ms | Tokens: {build_tok + ans_tok} | Status: OK")


if __name__ == "__main__":
    main()
