# PROJECT_CONTEXT.md — Cross-Tab Memory & Master Tracker

> **Purpose:** Single source of truth so any new chat tab or session picks up cleanly.

## 1. Current Scope (Reset to Radical Simplicity)
- **Repository:** `https://github.com/jai050803/RAG_Models_architectures.git` (GitHub profile: `jai050803`)
- **Strategy:** Keep it super simple and genuinely understood — **one standalone Python file** per RAG architecture, plus a clean, non-technical **React showcase page** explaining how it works, what we learned, and offering a direct download of the `.py` file.
- **Rules:**
  - **No comments in code** — clean, minimal, self-explanatory files.
  - **Never commit or push** unless the user explicitly asks.
  - **Keep exact 8 folder names:** `Naive_RAG`, `Multimodal_RAG`, `HyDE`, `Corrective_RAG`, `graph_RAG`, `Hybrid_RAG`, `Adaptive_RAG`, `Agentic_RAG`.
  - **Always-free tiers only** — never touch Supabase project `rozdabba` (`leywbehsusfmqoqkrijn`).

## 2. Environment & Account Facts
- **OS / Python:** Windows PowerShell 5.1, `venv/` (Python 3.11.9).
- **Working Free Stack:** Local `fastembed` (`BAAI/bge-small-en-v1.5`) + `faiss-cpu` (`IndexFlatIP`) + **Groq API free tier** (`openai/gpt-oss-120b`).
- **Gemini API Key Note:** Current GCP project returned `403 PERMISSION_DENIED` (free tier unavailable on that project).
- **Google Drive Knowledge Base (`sjai5803@gmail.com`):**
  - `RAG_Knowledge_Base/`: `1HYS0ln_wbTWlFhwc_qweyfQcFqpbrlMZ`
  - `docs/`: `1AxX7iAU_23LWAEyuSW6OCbQ49P9OPjo3` (contains `jai-revised.pdf` — ID `1J07s0sJa53eDAMT32mh3fPPVVJtCS2uI`)
  - `visuals/`: `1_a62uJYyO_ulECjM60GqlBAOGhgAGsqn`
  - `leads/`: `1louF37THNu714XnO_cicE15EYyxNzarp`
  - `brand/`: `1HR-SpX3jsBCJjzrJkzKQUrdfPl3U3TOb`
- **Supabase Org (`scale my startup`, `sijreblpcdbmcvzpnkvb`):** `scaleMyStartup` deleted (free slot open); `rozdabba` (`leywbehsusfmqoqkrijn`) active — **DO NOT TOUCH**.

## 3. What Exists Right Now
- [x] **`Naive_RAG/naive_rag.py`** — Single standalone 104-line comment-free script (reads `data/seed/*.md`, chunks by words with overlap, embeds locally with `fastembed`, indexes with FAISS `IndexFlatIP`, retrieves top-3 chunks, answers with Groq free tier). Verified live (**1,624 ms**).
- [x] **`data/seed/`** — 6 clean anonymized sample `.md` files.
- [x] **`frontend/`** — Minimal single-page React site (plain-English explanation, interactive 5-step architecture diagram, 3 honest build learnings, GitHub link, direct download of `naive_rag.py`).
- [x] **`requirements.txt`** — `fastembed`, `faiss-cpu`, `python-dotenv`, `numpy`, `requests`.
- [ ] **Next (whenever ready):** Add the next architecture (`HyDE/` or `Corrective_RAG/`) as another single standalone Python file + tab/card, or deploy `frontend/` to Vercel / GitHub Pages.
