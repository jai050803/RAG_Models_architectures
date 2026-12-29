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


def load_items() -> list[dict]:
    items = []
    for path in sorted(DOCS_DIR.iterdir()):
        if path.is_file() and path.suffix.lower() in {".md", ".txt"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
            for idx, piece in enumerate(chunk_words(text)):
                items.append(
                    {
                        "kind": "text",
                        "source": path.name,
                        "label": f"{path.name} (chunk {idx})",
                        "content": piece,
                    }
                )
    if VISUALS_DIR.exists():
        for path in sorted(VISUALS_DIR.iterdir()):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
                clean_title = path.stem.replace("_", " ")
                items.append(
                    {
                        "kind": "image",
                        "source": path.name,
                        "label": f"Image: {path.name}",
                        "path": str(path),
                        "content": f"Visual diagram or chart file named {clean_title}.",
                    }
                )
    return items


def build_shared_index(
    items: list[dict],
    text_embedder: TextEmbedding,
    image_embedder: ImageEmbedding,
) -> faiss.IndexFlatIP:
    text_indices = [i for i, item in enumerate(items) if item["kind"] == "text"]
    image_indices = [i for i, item in enumerate(items) if item["kind"] == "image"]

    dim = 512
    matrix = np.zeros((len(items), dim), dtype=np.float32)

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


def ask_llm(query_label: str, hits: list[tuple[dict, float]]) -> str:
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
    response = requests.post(GROQ_URL, json=payload, headers=headers, timeout=60)
    response.raise_for_status()
    return (response.json()["choices"][0]["message"].get("content") or "").strip()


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
        else "What diagrams, latency charts, or RAG trade-offs are available?"
    )

    start = time.perf_counter()
    items = load_items()
    text_embedder = TextEmbedding(model_name=TEXT_MODEL)
    image_embedder = ImageEmbedding(model_name=IMAGE_MODEL)
    index = build_shared_index(items, text_embedder, image_embedder)
    hits = retrieve(
        items,
        index,
        text_embedder,
        image_embedder,
        query=None if image_path else query,
        image_path=image_path,
        per_modality=2,
    )
    answer = ask_llm(query, hits)
    elapsed_ms = (time.perf_counter() - start) * 1000

    mode = f"image={image_path}" if image_path else f"text={query}"
    print(f"Query ({mode})\n")
    print("Answer:")
    print(answer)
    print("\nMatched Items (shared CLIP space):")
    for rec, score in hits:
        print(f"- [{rec['kind']}] {rec['label']} (score={score:.3f})")
    print(f"\nTime: {elapsed_ms:.0f} ms | Indexed: {len(items)} items")


if __name__ == "__main__":
    main()
