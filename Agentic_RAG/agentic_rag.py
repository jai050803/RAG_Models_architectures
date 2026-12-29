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
        "temperature": 0.1,
        "max_tokens": 800,
    }
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
    for attempt in range(4):
        res = requests.post(GROQ_URL, json=payload, headers=headers, timeout=60)
        if res.status_code == 429 and attempt < 3:
            wait = float(res.headers.get("retry-after", 4))
            log_step("retry", "rate_limit", f"HTTP 429 -> waiting {wait:.1f}s (attempt {attempt + 1}/3)")
            time.sleep(wait)
            continue
        if res.status_code >= 400:
            raise RuntimeError(f"Groq API {res.status_code}: {res.text[:300]}")
        data = res.json()
        text = (data["choices"][0]["message"].get("content") or "").strip()
        return text, int(data.get("usage", {}).get("total_tokens", 0))
    return "", 0


def tool_local_search(query: str) -> tuple[str, str]:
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
    hits = [(records[int(i)], float(s)) for s, i in zip(scores[0], ids[0]) if i >= 0]
    summary = ", ".join(f"{r['source']}:{s:.3f}" for r, s in hits)
    obs = "\n".join(f"[{r['source']}] {r['text']}" for r, _ in hits)
    return obs, f"matched {len(hits)} chunks ({summary})"


def tool_web_search(query: str) -> tuple[str, str]:
    lines = []
    try:
        with DDGS() as ddgs:
            for item in ddgs.text(query, max_results=3):
                lines.append(f"[web: {item.get('href', '')}] {item.get('title', '')} — {item.get('body', '')}")
    except Exception:
        return f"No web results found for '{query}'. Try search_notes instead.", "0 hits (fallback safe)"
    if not lines:
        return f"No web results found for '{query}'. Try search_notes instead.", "0 hits"
    return "\n".join(lines), f"fetched {len(lines)} web snippets"


def tool_show_catalog(_: str) -> tuple[str, str]:
    files = sorted(p.name for p in DATA_DIR.rglob("*") if p.is_file())
    return "Available files: " + ", ".join(files), f"listed {len(files)} files"


TOOLS = {
    "search_notes": tool_local_search,
    "search_web": tool_web_search,
    "show_catalog": tool_show_catalog,
}


def plan_next_action(goal: str, memory: list[str]) -> tuple[dict, int]:
    history = "\n\n".join(memory) if memory else "No observations yet."
    system = (
        "You are a research planner. Choose one next step from these options: "
        "search_notes, search_web, show_catalog, or FINISH.\n"
        "Respond with plain text JSON only, never function calls.\n"
        'Exact format: {"action": "search_notes|search_web|show_catalog|FINISH", "input": "short query"}'
    )
    raw, tokens = ask_groq(system, f"Goal: {goal}\n\nMemory:\n{history}")
    cleaned = raw.strip().strip("`").removeprefix("json").strip()
    try:
        parsed = json.loads(cleaned)
        if parsed.get("action") in (*TOOLS.keys(), "FINISH"):
            return parsed, tokens
    except Exception:
        pass
    return {"action": "search_notes", "input": goal}, tokens


def main() -> None:
    goal = " ".join(sys.argv[1:]).strip() or "Compare our local RAG offerings with what FAISS is used for in industry."
    total_start = time.perf_counter()
    total_tokens = 0
    memory = []
    trace = []

    print(f"Agentic RAG Run | goal=\"{goal}\" | max_steps=3\n", flush=True)

    for step_num in range(1, 4):
        t0 = time.perf_counter()
        decision, plan_tok = plan_next_action(goal, memory)
        total_tokens += plan_tok
        action = decision["action"]
        arg = str(decision.get("input", goal))
        log_step(f"{step_num}/3", "plan", f"chosen={action} arg=\"{arg}\" tokens={plan_tok}", (time.perf_counter() - t0) * 1000)
        trace.append(f"Step {step_num}: {action}({arg})")
        if action == "FINISH":
            log_step(f"{step_num}/3", "stop", "agent decided evidence is sufficient")
            break
        t0 = time.perf_counter()
        observation, summary = TOOLS[action](arg)
        log_step(f"{step_num}/3", action, f"expect=relevant evidence -> {summary}", (time.perf_counter() - t0) * 1000)
        memory.append(f"Observation from {action}({arg}):\n{observation[:1200]}")

    t0 = time.perf_counter()
    evidence = "\n\n".join(memory)
    answer, ans_tok = ask_groq(
        "Write a clear, grounded answer using only the gathered observations and cite sources.",
        f"Goal: {goal}\n\nObservations:\n{evidence}",
    )
    total_tokens += ans_tok
    log_step("final", "llm_generate", f"model={GROQ_MODEL} | observations={len(memory)} -> tokens={ans_tok}", (time.perf_counter() - t0) * 1000)

    total_ms = (time.perf_counter() - total_start) * 1000
    print("\n--- Answer ---")
    print(answer)
    print("\n--- Trace & Metrics ---")
    for line in trace:
        print(f"- {line}")
    print(f"Total: {total_ms:.0f} ms | Steps: {len(trace)}/3 | Tokens: {total_tokens} | Status: OK")


if __name__ == "__main__":
    main()
