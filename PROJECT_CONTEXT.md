# PROJECT_CONTEXT.md — Cross-Tab Memory & Master Tracker

> **Purpose:** Single source of truth for this project so any new chat tab or session can pick up immediately with full context.

## 1. Goal & Repo Identity
- **Repository:** `https://github.com/jai050803/RAG_Models_architectures.git` (GitHub profile: `jai050803`)
- **Objective:** Implement all **8 RAG architectures** on a **single free multimodal data source** (Google Drive + optional Kaggle CSV + reproducible `data/seed/`), benchmark them side-by-side (faithfulness, recall, relevancy, latency, token cost), and run them daily via **GitHub Actions** as an autonomous AI content & growth team feeding a **Next.js web arena** + **Flutter command center app**.
- **Resume / Target:** MAANG / FAANG (Google, Microsoft, Amazon) caliber — emphasize *indexing, retrieval design, evaluation, trade-offs, cost routing, MCP tool orchestration, and human-in-the-loop safety*.
- **Interview Note:** RAG pipelines are **not trained** like model weights; say *"indexed, configured, tuned, and benchmarked"*.
- **Build Strategy:** **Smallest working slice first** (incremental 12-step ladder below).
- **Coding & Git Rules:** **No comments in code**, clean/simple files, **NEVER commit or push** (user controls exact commit dates). Always run a quick availability check before starting each step.
- **Deferred Assets:** Visuals (`visuals/`) and project writeups (`docs/`) will be created right when we reach their step — do not block earlier steps on them.
- **Daily Auto-Research Ingestor (Planned for Step 10/11):** A zero-key daily fetcher using **arXiv API + Hacker News / DuckDuckGo (`ddgs`)** to pull **10 fresh AI/startup research items per day** into the knowledge base (replaces stale manual Kaggle datasets!).

## 2. Exact 8 Folders & Team Roles
Keep these folder names exact (note lowercase `g` in `graph_RAG`):

| # | Folder | Daily AI Team Role | Why This Architecture Fits |
| :--- | :--- | :--- | :--- |
| 01 | `Naive_RAG/` | Baseline FAQ & Portfolio Assistant | Simple single-passage lookup; baseline benchmark |
| 02 | `Multimodal_RAG/` | Instagram Post & Carousel Creator | Matches diagrams/charts/screenshots + writes copy |
| 03 | `HyDE/` | LinkedIn Thought-Leadership Writer | Hypothetical draft bridges casual prompt ↔ technical docs |
| 04 | `Corrective_RAG/` | Fact-Checker & Industry Trend Brief | Grades local chunks; falls back to live web search |
| 05 | `graph_RAG/` | Client Outreach & Account Mapper | Multi-hop links (`Lead → Problem → Project → Skill`) |
| 06 | `Hybrid_RAG/` | Sales Proposal & Pitch Builder | Parallel Vector (exact numbers) + Graph (relationships) |
| 07 | `Adaptive_RAG/` | Smart Query Triage & Cost Router | Routes `SIMPLE` / `MODERATE` / `COMPLEX` to save tokens |
| 08 | `Agentic_RAG/` | Chief of Staff / Daily Executive Brief | ReAct/CoT loop + MCP servers (`local`, `web`, `cloud`) |

**Safety rule:** Daily automation writes **drafts** with status `pending_review` — never blind auto-posting or auto-emailing.

## 3. Environment & Connected Account Facts
- **OS / Shell:** Windows PowerShell 5.1 (virtual environment created by user at `venv/`, **Python 3.11.9**; `uv` also installed at `C:\Users\sjai5\.local\bin\uv.exe`).
- **Git:** `v2.53.0` (`origin` = `https://github.com/jai050803/RAG_Models_architectures.git`).
- **GitHub CLI plugin account:** Connected as `developer-number-05` (note: repo is under `jai050803`; verify push permissions / Actions secrets on `jai050803`).
- **Google Drive plugin account:** Connected as `sjai5803@gmail.com`.
- **Supabase MCP Org:** `scale my startup` (`sijreblpcdbmcvzpnkvb`)
  - Free-tier slot is **OPEN** (`scaleMyStartup` deleted).
  - `rozdabba` (`leywbehsusfmqoqkrijn`, `ap-south-1`, **`ACTIVE_HEALTHY`**) — **DO NOT TOUCH!**
- **Google Drive Knowledge Base (CREATED!):**
  - `RAG_Knowledge_Base/`: `1HYS0ln_wbTWlFhwc_qweyfQcFqpbrlMZ` (`https://drive.google.com/drive/folders/1HYS0ln_wbTWlFhwc_qweyfQcFqpbrlMZ`)
  - `docs/`: `1AxX7iAU_23LWAEyuSW6OCbQ49P9OPjo3` (contains `jai-revised.pdf` — ID `1J07s0sJa53eDAMT32mh3fPPVVJtCS2uI`)
  - `visuals/`: `1_a62uJYyO_ulECjM60GqlBAOGhgAGsqn`
  - `leads/`: `1louF37THNu714XnO_cicE15EYyxNzarp`
  - `brand/`: `1HR-SpX3jsBCJjzrJkzKQUrdfPl3U3TOb`

## 4. Always-Free Tech Stack (No Expiring Trials)
| Layer | Tool | Why / Watch-out |
| :--- | :--- | :--- |
| Primary LLM | **Google Gemini API** free tier (`gemini-2.5-flash`) | Always-free tier with rate limits; supports text + vision. |
| Fast Router/Grader LLM | **Groq API** free tier (optional) | Always-free tier, ultra-fast for Adaptive/Corrective; falls back to Gemini. |
| Local Embeddings | **`sentence-transformers`** (`BAAI/bge-small-en-v1.5`) or Gemini Embeddings | Zero quota limits locally/CI. |
| Web Search | **DuckDuckGo (`ddgs`)** | 100% free, zero API key (no trial expiry). |
| Vector + App DB | **Supabase Free Tier** (`pgvector` + Postgres + REST) | Always-free (500 MB); pauses after 7 days idle, kept awake by daily cron. |
| Graph DB (v1) | **NetworkX** (JSON saved locally / Supabase) | 100% free, zero pause, zero extra account. |
| Automation | **GitHub Actions** | Unlimited on public repos; 2,000 mins/mo on private. |
| Backend API (Live Q&A) | **FastAPI** on **Hugging Face Spaces** (Docker, free) | Always-free (no credit card); sleeps when idle (OK — daily feed reads Supabase directly). |
| Web Frontend | **Next.js + Tailwind** on **Vercel Hobby (Free)** | Always-free, zero cold start. |
| Mobile Frontend | **Flutter** (APK via GitHub Releases) | 100% free, no Play Store fee required. |

## 5. Materials Gathering Checklist (User Action vs. Agent)
- [x] **NOW (for Steps 1–9):** `GEMINI_API_KEY` + `GEMINI_MODEL` (`gemini-helium`, confirmed available by user), `GROQ_API_KEY` + `GROQ_MODEL` (`openai/gpt-oss-120b`) set in `.env`
- [x] **Virtual env ready:** `venv/` (Python 3.11.9) created by user and added to `.gitignore`
- [x] **Sample knowledge docs ready:** 6 clean anonymized docs created in `data/seed/` (`01_profile_and_skills.md` through `06_brand_voice.md`)
- [x] **DONE (partial):** Resume `jai-revised.pdf` uploaded to Drive `docs/`; `scaleMyStartup` deleted (free Supabase slot ready!)
- [ ] **DEFERRED:** Visuals (`visuals/`) → Step 8; Project writeups (`docs/`) → Steps 6–7; Daily 10-item auto-research fetcher (arXiv/HN/DDG) → Step 10/11 (optional 1 Kaggle CSV anytime)
- [ ] **LATER (before Step 10):** Create new free Supabase project (`rag-architectures`) in `ap-south-1` via MCP
- [ ] **LATER (before Step 10):** Google Cloud Service Account JSON (read-only Drive API v3) shared with `RAG_Knowledge_Base/` folder for GitHub Actions sync
- [ ] **LATER (before Step 11):** Switch GitHub plugin account to `jai050803` + add GitHub Actions Secrets on `jai050803/RAG_Models_architectures`
- [ ] **LATER (before Step 12):** Free Vercel account (connected to GitHub) + Free Hugging Face account (for FastAPI Docker Space) + Flutter SDK installed locally

## 6. 12-Step Incremental Build Checklist
- [ ] **Step 1:** Minimal `shared/` + `data/seed/` (5–6 docs) + `Naive_RAG/` (local JSON/numpy vector store)
- [ ] **Step 2:** `HyDE/` (reuses Step 1 store; side-by-side Naive vs. HyDE)
- [ ] **Step 3:** `Corrective_RAG/` (structured grader + free `ddgs` DuckDuckGo web fallback)
- [ ] **Step 4:** `Adaptive_RAG/` (`SIMPLE` / `MODERATE` / `COMPLEX` router + token savings log)
- [ ] **Step 5:** `shared/eval.py` + `data/eval/golden_qa.json` (15 Q&As → `results/benchmark.md` for RAGs 1–4)
- [ ] **Step 6:** `graph_RAG/` (NetworkX JSON + `leads.csv` → personalized client outreach draft)
- [ ] **Step 7:** `Hybrid_RAG/` (parallel Vector + Graph fusion → tailored pitch/proposal)
- [ ] **Step 8:** `Multimodal_RAG/` (diagrams + Gemini vision → Instagram post + asset match)
- [ ] **Step 9:** `Agentic_RAG/` + Python MCP servers (`local_data`, `web_search`) → Daily Brief + **8-way benchmark**
- [ ] **Step 10:** Swap local storage → **Supabase `pgvector`** + **Google Drive API sync**
- [ ] **Step 11:** **GitHub Actions** daily cron (`daily_ai_team.yml`, `sync_gdrive.yml`, `eval_benchmark.yml`)
- [ ] **Step 12:** **FastAPI** (HF Spaces) → **Next.js RAG Arena** (Vercel) → **Flutter Command Center App** (APK)

## 7. Next Action
`venv/` (Python 3.11.9), `.env`, and `data/seed/` (6 docs) are ready. Next (on user go-ahead): install minimal Step 1 packages into `venv/` and build clean, comment-free `shared/` + `Naive_RAG/`.
