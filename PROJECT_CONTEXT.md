# PROJECT_CONTEXT.md — Cross-Tab Memory & Master Tracker

> **Purpose:** Single source of truth so any new chat tab or session picks up cleanly.

## 1. Current Scope (All 8 Standalone RAG Architectures Complete!)
- **Repository:** `https://github.com/jai050803/RAG_Models_architectures.git` (GitHub profile: `jai050803`)
- **Strategy:** Simple, readable, human-style, comment-free standalone Python files — one per exact folder — plus a calm, plain-English 8-card **React showcase site** with interactive architecture diagrams, real build learnings, GitHub links, and direct `.py` downloads.
- **Rules:**
  - **No comments in code** — clean, minimal, self-explanatory files.
  - **Never commit or push** unless the user explicitly asks.
  - **Always-free tiers only** — never touch Supabase project `rozdabba` (`leywbehsusfmqoqkrijn`).

## 2. Verified Free Stack
- **Embeddings:** Local `fastembed` (`BAAI/bge-small-en-v1.5` + `Qdrant/clip-ViT-B-32-text`/`vision` for Multimodal)
- **Vector / Graph / Web:** `faiss-cpu`, `networkx`, `ddgs` (zero-key DuckDuckGo)
- **LLM:** Groq API free tier (`openai/gpt-oss-120b`) — with HTTP 429 retry backoff on multi-call scripts
- **Frontend:** Vite + React (`frontend/`), zero backend, direct download of all 8 `.py` files from `frontend/public/`

## 3. All 8 RAG Architectures (8 / 8 Verified Live!)
- [x] `01` `Naive_RAG/naive_rag.py` — **1.6s** (committed in `3d18fdf`)
- [x] `02` `Multimodal_RAG/multimodal_rag.py` — **3.1s image / 4.5s text** (per-modality retrieval fixing CLIP modality gap!)
- [x] `03` `HyDE/hyde.py` — **3.6s** (hypothetical draft → search → grounded real answer)
- [x] `04` `Corrective_RAG/corrective_rag.py` — **2.5s** (`CORRECT` / `AMBIGUOUS` / `INCORRECT` grader + `ddgs` fallback)
- [x] `05` `graph_RAG/graph_rag.py` — **10.6s** (74 entities, 39 links, 2-hop NetworkX walk)
- [x] `06` `Hybrid_RAG/hybrid_rag.py` — **8.1s** (FAISS passages + NetworkX links fused)
- [x] `07` `Adaptive_RAG/adaptive_rag.py` — **3.6s** (`SIMPLE` / `MODERATE` / `COMPLEX` router + token tracking)
- [x] `08` `Agentic_RAG/agentic_rag.py` — **10.2s** (ReAct loop, max 3 steps, `search_notes` / `search_web` / `show_catalog`)
- [x] `frontend/` — Calm 8-card gallery + individual plain-English architecture views + interactive 5-step diagrams + real learnings + direct `.py` downloads.

## 4. Next Action
All 8 architectures + frontend are complete and verified live locally (items `02`–`08` uncommitted per user rule). Next options whenever ready:
1. Commit & push changes
2. Deploy `frontend/` free on Vercel (Root Directory: `frontend`) or GitHub Pages
3. Polish root `README.md` with the 8-model summary table & live link
