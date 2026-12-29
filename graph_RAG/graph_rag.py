import json
import os
import sys
import time
from pathlib import Path
import networkx as nx
import requests
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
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


def extract_triples(filename: str, text: str) -> tuple[list[dict], int]:
    system = (
        "Extract 5 to 8 key factual relationships from the document as a JSON array of objects "
        'with keys "subject", "relation", "object". Return raw JSON only.'
    )
    raw, tokens = ask_groq(system, f"Document ({filename}):\n{text[:2500]}")
    cleaned = raw.strip().strip("`").removeprefix("json").strip()
    try:
        data = json.loads(cleaned)
        valid = [t for t in data if isinstance(t, dict) and {"subject", "relation", "object"} <= t.keys()]
        return valid, tokens
    except Exception:
        return [], tokens


def build_graph(folder: Path) -> tuple[nx.DiGraph, int]:
    graph = nx.DiGraph()
    total_tokens = 0
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in {".md", ".txt"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
            triples, tokens = extract_triples(path.name, text)
            total_tokens += tokens
            for triple in triples:
                src = str(triple["subject"]).strip()
                rel = str(triple["relation"]).strip()
                dst = str(triple["object"]).strip()
                if src and dst:
                    graph.add_edge(src, dst, relation=rel, source=path.name)
            log_step("1/4", "extract_triples", f"file={path.name} -> edges_added={len(triples)} tokens={tokens}")
    return graph, total_tokens


def find_subgraph_facts(graph: nx.DiGraph, query: str, max_hops: int = 2) -> tuple[list[str], int]:
    words = [w.lower().strip("?,.") for w in query.split() if len(w) > 2]
    anchors = [node for node in graph.nodes if any(word in node.lower() for word in words)]
    if not anchors:
        anchors = list(graph.nodes)[:5]

    visited_edges = []
    seen = set()
    frontier = set(anchors[:6])
    for _ in range(max_hops):
        next_frontier = set()
        for node in frontier:
            for _, target, data in graph.out_edges(node, data=True):
                key = (node, data["relation"], target)
                if key not in seen:
                    seen.add(key)
                    visited_edges.append(f"{node} --[{data['relation']}]--> {target} ({data['source']})")
                    next_frontier.add(target)
            for source_node, _, data in graph.in_edges(node, data=True):
                key = (source_node, data["relation"], node)
                if key not in seen:
                    seen.add(key)
                    visited_edges.append(f"{source_node} --[{data['relation']}]--> {node} ({data['source']})")
                    next_frontier.add(source_node)
        frontier = next_frontier
    return visited_edges[:18], len(anchors)


def answer_from_graph(query: str, facts: list[str]) -> tuple[str, int]:
    joined = "\n".join(f"- {fact}" for fact in facts)
    system = "Answer the question strictly by following the connected graph relationships below. Cite filenames."
    return ask_groq(system, f"Graph Relationships:\n{joined}\n\nQuestion: {query}")


def main() -> None:
    query = " ".join(sys.argv[1:]).strip() or "How do Jai's skills connect to the RAG projects and services?"
    total_start = time.perf_counter()

    print(f"Graph RAG Run | query=\"{query}\"\n", flush=True)

    t0 = time.perf_counter()
    graph, build_tok = build_graph(DATA_DIR)
    log_step("2/4", "graph_ready", f"nodes={graph.number_of_nodes()} edges={graph.number_of_edges()} tokens={build_tok}", (time.perf_counter() - t0) * 1000)

    t0 = time.perf_counter()
    facts, anchor_count = find_subgraph_facts(graph, query, max_hops=2)
    log_step("3/4", "traverse_graph", f"hops=2 anchors={anchor_count} -> facts={len(facts)}", (time.perf_counter() - t0) * 1000)

    t0 = time.perf_counter()
    answer, ans_tok = answer_from_graph(query, facts)
    log_step("4/4", "llm_generate", f"model={GROQ_MODEL} -> tokens={ans_tok}", (time.perf_counter() - t0) * 1000)

    total_ms = (time.perf_counter() - total_start) * 1000
    print("\n--- Answer ---")
    print(answer)
    print("\n--- Traversed Links (Top 10) ---")
    for fact in facts[:10]:
        print(f"- {fact}")
    print(f"Total: {total_ms:.0f} ms | Graph: {graph.number_of_nodes()}n/{graph.number_of_edges()}e | Tokens: {build_tok + ans_tok} | Status: OK")


if __name__ == "__main__":
    main()
