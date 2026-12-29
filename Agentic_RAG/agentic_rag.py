import json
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


def ask_groq(system: str, prompt: str) -> str:
    if not GROQ_API_KEY:
        raise ValueError("Set GROQ_API_KEY in .env before running.")
    payload = {
        "model": GROQ_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.1,
        "max_tokens": 800,
    }
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
    for attempt in range(4):
        res = requests.post(GROQ_URL, json=payload, headers=headers, timeout=60)
        if res.status_code == 429 and attempt < 3:
            time.sleep(float(res.headers.get("retry-after", 4)))
            continue
        if res.status_code >= 400:
            raise RuntimeError(f"Groq API {res.status_code}: {res.text[:300]}")
        return (res.json()["choices"][0]["message"].get("content") or "").strip()
    return ""


def tool_local_search(query: str) -> str:
    records = []
    for path in sorted(DATA_DIR.iterdir()):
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
    q_vec = np.ascontiguousarray(list(embedder.embed([query])), dtype=np.float32)
    faiss.normalize_L2(q_vec)
    scores, ids = index.search(q_vec, 3)
    return "\n".join(f"[{records[int(i)]['source']}] {records[int(i)]['text']}" for i in ids[0] if i >= 0)


def tool_web_search(query: str) -> str:
    lines = []
    with DDGS() as ddgs:
        for item in ddgs.text(query, max_results=3):
            lines.append(f"[web: {item.get('href', '')}] {item.get('title', '')} — {item.get('body', '')}")
    return "\n".join(lines)


def tool_show_catalog(_: str) -> str:
    files = sorted(p.name for p in DATA_DIR.rglob("*") if p.is_file())
    return "Available files: " + ", ".join(files)


TOOLS = {
    "search_notes": tool_local_search,
    "search_web": tool_web_search,
    "show_catalog": tool_show_catalog,
}


def plan_next_action(goal: str, memory: list[str]) -> dict:
    history = "\n\n".join(memory) if memory else "No observations yet."
    system = (
        "You are a research planner. Choose one next step from these options: "
        "search_notes, search_web, show_catalog, or FINISH.\n"
        "Respond with plain text JSON only, never function calls.\n"
        'Exact format: {"action": "search_notes|search_web|show_catalog|FINISH", "input": "short query"}'
    )
    raw = ask_groq(system, f"Goal: {goal}\n\nMemory:\n{history}")
    cleaned = raw.strip().strip("`").removeprefix("json").strip()
    try:
        parsed = json.loads(cleaned)
        if parsed.get("action") in (*TOOLS.keys(), "FINISH"):
            return parsed
    except Exception:
        pass
    return {"action": "search_notes", "input": goal}


def main() -> None:
    goal = " ".join(sys.argv[1:]).strip() or "Compare our local RAG offerings with what FAISS is used for in industry."
    start = time.perf_counter()
    memory = []
    steps_taken = []

    for step_num in range(1, 4):
        decision = plan_next_action(goal, memory)
        action = decision["action"]
        arg = str(decision.get("input", goal))
        steps_taken.append(f"Step {step_num}: {action}({arg})")
        if action == "FINISH":
            break
        observation = TOOLS[action](arg)
        memory.append(f"Observation from {action}({arg}):\n{observation[:1200]}")

    evidence = "\n\n".join(memory)
    answer = ask_groq(
        "Write a clear, grounded answer using only the gathered observations and cite sources.",
        f"Goal: {goal}\n\nObservations:\n{evidence}",
    )

    print(f"Goal: {goal}\n")
    print("Agent Trace:")
    for step in steps_taken:
        print(f"- {step}")
    print("\nFinal Answer:")
    print(answer)
    print(f"\nTime: {(time.perf_counter() - start) * 1000:.0f} ms")


if __name__ == "__main__":
    main()
