import os
import sys
import time
from pathlib import Path
import faiss
import numpy as np
import requests
from dotenv import load_dotenv
from fastembed import ImageEmbedding, TextEmbedding

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
TEXT_MODEL = "Qdrant/clip-ViT-B-32-text"
IMAGE_MODEL = "Qdrant/clip-ViT-B-32-vision"
DOCS_DIR = BASE_DIR / "data" / "seed"
VISUALS_DIR = DOCS_DIR / "visuals"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

SYSTEM_PROMPT = (
    "Answer the question strictly using the retrieved text passages and visual asset names. "
    "Cite filenames in brackets like [05_rag_engineering_notes.md] or [rag_architecture_diagram.png]. "
    "If the evidence is missing, say so clearly."
)


def log_step(step: str, name: str, detail: str, ms: float | None = None) -> None:
    suffix = f" ({ms:.0f} ms)" if ms is not None else ""
    print(f"[{step}] {name:<16} | {detail}{suffix}", flush=True)


def chunk_words(text: str, max_words: int = 55, overlap: int = 10) -> list[str]:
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


def load_items() -> tuple[list[dict], int, int]:
    items = []
    text_count = 0
    image_count = 0
    for path in sorted(DOCS_DIR.iterdir()):
        if path.is_file() and path.suffix.lower() in {".md", ".txt"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
            for idx, piece in enumerate(chunk_words(text)):
                text_count += 1
                items.append(
                    {
                        "kind": "text",
                        "source": path.name,
                        "label": f"{path.name}#{idx}",
                        "content": piece,
                    }
                )
    if VISUALS_DIR.exists():
        for path in sorted(VISUALS_DIR.iterdir()):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
                image_count += 1
                clean_title = path.stem.replace("_", " ")
                items.append(
                    {
                        "kind": "image",
                        "source": path.name,
                        "label": path.name,
                        "path": str(path),
                        "content": f"Visual diagram or chart file named {clean_title}.",
                    }
                )
    return items, text_count, image_count


def build_shared_index(
    items: list[dict],
    text_embedder: TextEmbedding,
    image_embedder: ImageEmbedding,
) -> faiss.IndexFlatIP:
    text_indices = [i for i, item in enumerate(items) if item["kind"] == "text"]
    image_indices = [i for i, item in enumerate(items) if item["kind"] == "image"]
    matrix = np.zeros((len(items), 512), dtype=np.float32)

    if text_indices:
        text_vecs = np.array(
            list(text_embedder.embed([items[i]["content"] for i in text_indices])),
            dtype=np.float32,
        )
        for pos, vec in zip(text_indices, text_vecs):
            matrix[pos] = vec

    if image_indices:
        image_vecs = np.array(
            list(image_embedder.embed([items[i]["path"] for i in image_indices])),
            dtype=np.float32,
        )
        for pos, vec in zip(image_indices, image_vecs):
            matrix[pos] = vec

    faiss.normalize_L2(matrix)
    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)
    return index


def retrieve(
    items: list[dict],
    index: faiss.IndexFlatIP,
    text_embedder: TextEmbedding,
    image_embedder: ImageEmbedding,
    query: str | None = None,
    image_path: str | None = None,
    per_modality: int = 2,
) -> list[tuple[dict, float]]:
    if image_path:
        q_vec = np.ascontiguousarray(list(image_embedder.embed([image_path])), dtype=np.float32)
    else:
        q_vec = np.ascontiguousarray(list(text_embedder.embed([query or ""])), dtype=np.float32)
    faiss.normalize_L2(q_vec)
    scores, ids = index.search(q_vec, len(items))
    picked: list[tuple[dict, float]] = []
    counts = {"text": 0, "image": 0}
    for s, i in zip(scores[0], ids[0]):
        if i < 0:
            continue
        rec = items[int(i)]
        kind = rec["kind"]
        if counts[kind] < per_modality:
            picked.append((rec, float(s)))
            counts[kind] += 1
        if counts["text"] >= per_modality and counts["image"] >= per_modality:
            break
    return picked


def ask_llm(query_label: str, hits: list[tuple[dict, float]]) -> tuple[str, dict]:
    if not GROQ_API_KEY:
        raise ValueError("Set GROQ_API_KEY in .env before running.")
    context = "\n\n".join(
        f"[{rec['source']} | {rec['kind']}] {rec['content']}" for rec, _ in hits
    )
    payload = {
        "model": GROQ_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Retrieved Evidence:\n{context}\n\nQuery: {query_label}"},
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
        return (data["choices"][0]["message"].get("content") or "").strip(), data.get("usage", {})
    return "", {}


def main() -> None:
    args = sys.argv[1:]
    image_path = None
    if "--image" in args:
        idx = args.index("--image")
        if idx + 1 < len(args):
            image_path = args[idx + 1]
            args = args[:idx] + args[idx + 2 :]
    query = " ".join(args).strip() or (
        f"Explain what this visual ({Path(image_path).name}) relates to in our notes."
        if image_path
        else "Show me architecture diagrams and RAG trade-offs"
    )
    mode = f"image={image_path}" if image_path else f"text=\"{query}\""
    total_start = time.perf_counter()

    print(f"Multimodal RAG Run | {mode}\n", flush=True)

    t0 = time.perf_counter()
    items, text_count, image_count = load_items()
    log_step("1/4", "load_items", f"text_chunks={text_count} images={image_count} -> total={len(items)}", (time.perf_counter() - t0) * 1000)

    t0 = time.perf_counter()
    text_embedder = TextEmbedding(model_name=TEXT_MODEL)
    image_embedder = ImageEmbedding(model_name=IMAGE_MODEL)
    index = build_shared_index(items, text_embedder, image_embedder)
    log_step("2/4", "shared_index", f"model=CLIP-ViT-B-32 | dim=512 vectors={index.ntotal}", (time.perf_counter() - t0) * 1000)

    t0 = time.perf_counter()
    hits = retrieve(
        items,
        index,
        text_embedder,
        image_embedder,
        query=None if image_path else query,
        image_path=image_path,
        per_modality=2,
    )
    summary = ", ".join(f"{r['kind']}:{r['label']}={s:.3f}" for r, s in hits)
    log_step("3/4", "cross_retrieve", f"expect=top 2 text + top 2 image -> {summary}", (time.perf_counter() - t0) * 1000)

    t0 = time.perf_counter()
    answer, usage = ask_llm(query, hits)
    tokens = int(usage.get("total_tokens", 0))
    log_step("4/4", "llm_generate", f"model={GROQ_MODEL} -> tokens={tokens}", (time.perf_counter() - t0) * 1000)

    total_ms = (time.perf_counter() - total_start) * 1000
    print("\n--- Answer ---")
    print(answer)
    print("\n--- Evidence & Metrics ---")
    for rec, score in hits:
        print(f"- [{rec['kind']}] {rec['label']} (score={score:.3f})")
    print(f"Total: {total_ms:.0f} ms | Indexed: {len(items)} items | Tokens: {tokens} | Status: OK")


if __name__ == "__main__":
    main()
