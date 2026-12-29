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
        "max_tokens": 900,
    }
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
    for attempt in range(4):
        res = requests.post(GROQ_URL, json=payload, headers=headers, timeout=60)
        if res.status_code != 429 or attempt == 3:
            res.raise_for_status()
            return (res.json()["choices"][0]["message"].get("content") or "").strip()
        time.sleep(float(res.headers.get("retry-after", 4)))
    return ""


def extract_triples(filename: str, text: str) -> list[dict]:
    system = (
        "Extract 5 to 8 key factual relationships from the document as a JSON array of objects "
        'with keys "subject", "relation", "object". Return raw JSON only.'
    )
    raw = ask_groq(system, f"Document ({filename}):\n{text[:2500]}")
    cleaned = raw.strip().strip("`").removeprefix("json").strip()
    try:
        data = json.loads(cleaned)
        return [t for t in data if isinstance(t, dict) and {"subject", "relation", "object"} <= t.keys()]
    except Exception:
        return []


def build_graph(folder: Path) -> nx.DiGraph:
    graph = nx.DiGraph()
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in {".md", ".txt"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
            for triple in extract_triples(path.name, text):
                src = str(triple["subject"]).strip()
                rel = str(triple["relation"]).strip()
                dst = str(triple["object"]).strip()
                if src and dst:
                    graph.add_edge(src, dst, relation=rel, source=path.name)
    return graph


def find_subgraph_facts(graph: nx.DiGraph, query: str, max_hops: int = 2) -> list[str]:
    words = [w.lower().strip("?,.") for w in query.split() if len(w) > 2]
    anchors = [
        node for node in graph.nodes
        if any(word in node.lower() for word in words)
    ]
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
    return visited_edges[:18]


def answer_from_graph(query: str, facts: list[str]) -> str:
    joined = "\n".join(f"- {fact}" for fact in facts)
    system = "Answer the question strictly by following the connected graph relationships below. Cite filenames."
    return ask_groq(system, f"Graph Relationships:\n{joined}\n\nQuestion: {query}")


def main() -> None:
    query = " ".join(sys.argv[1:]).strip() or "How do Jai's skills connect to the RAG projects and services?"
    start = time.perf_counter()

    graph = build_graph(DATA_DIR)
    facts = find_subgraph_facts(graph, query, max_hops=2)
    answer = answer_from_graph(query, facts)

    print(f"Query: {query}")
    print(f"Graph Built: {graph.number_of_nodes()} entities, {graph.number_of_edges()} links\n")
    print("Answer:")
    print(answer)
    print("\nTraversed Links:")
    for fact in facts[:10]:
        print(f"- {fact}")
    print(f"\nTime: {(time.perf_counter() - start) * 1000:.0f} ms")


if __name__ == "__main__":
    main()
