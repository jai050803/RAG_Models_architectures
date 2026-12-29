# RAG Models & Architectures

A clean, standalone implementation of **8 Retrieval-Augmented Generation (RAG) architectures** running on a single shared knowledge base using **100% free-tier tools** — paired with a minimal **React showcase** featuring interactive flow diagrams, plain-English explanations, real build learnings, and direct `.py` downloads.

Each architecture lives in its own folder as **one readable, dependency-light Python file** (no heavy frameworks or hidden magic), making it easy to study, run, compare, and adapt.

---

## Comparison & Verified Results

All 8 models were run live against the shared sample corpus in [`data/seed/`](data/seed/) (`6` markdown files + `3` sample diagrams) using local embeddings (`fastembed` / `CLIP ONNX`), `FAISS` (`IndexFlatIP`), `NetworkX`, zero-key DuckDuckGo (`ddgs`), and Groq's free tier (`openai/gpt-oss-120b`).

| # | Architecture | File | Stack | Verified Runtime | Best Used When |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **01** | **Naive RAG** | [`Naive_RAG/naive_rag.py`](Naive_RAG/naive_rag.py) | `fastembed` + `FAISS` + Groq | **1.6 s** | Answers sit clearly in 1–2 passages |
| **02** | **Multimodal RAG** | [`Multimodal_RAG/multimodal_rag.py`](Multimodal_RAG/multimodal_rag.py) | Local **CLIP** + shared `FAISS` + Groq | **3.1 s** (image) / **4.5 s** (text) | Answers live in diagrams, charts, or photos |
| **03** | **HyDE** | [`HyDE/hyde.py`](HyDE/hyde.py) | Draft LLM + `FAISS` + Groq | **3.6 s** | Questions are worded differently from docs |
| **04** | **Corrective RAG** | [`Corrective_RAG/corrective_rag.py`](Corrective_RAG/corrective_rag.py) | Grader + `FAISS` + **DuckDuckGo** | **2.5 s** | Local docs may be missing or outdated |
| **05** | **Graph RAG** | [`graph_RAG/graph_rag.py`](graph_RAG/graph_rag.py) | LLM triples + **`NetworkX`** (2-hop) | **10.6 s** | Answers connect facts across multiple files |
| **06** | **Hybrid RAG** | [`Hybrid_RAG/hybrid_rag.py`](Hybrid_RAG/hybrid_rag.py) | `FAISS` + **`NetworkX`** fused | **8.1 s** | Queries need both exact quotes and links |
| **07** | **Adaptive RAG** | [`Adaptive_RAG/adaptive_rag.py`](Adaptive_RAG/adaptive_rag.py) | Router + `FAISS` + token tracking | **3.6 s** | Mixed easy/hard traffic where cost matters |
| **08** | **Agentic RAG** | [`Agentic_RAG/agentic_rag.py`](Agentic_RAG/agentic_rag.py) | ReAct loop (max 3) + 3 tools | **10.2 s** | One search pass is not enough |

*(Runtimes are warm-cache single-query measurements on CPU + Groq free API, not large-scale production load tests.)*

---

## Architecture Breakdown & What We Learned

### 01 · Naive RAG — The Baseline
- **What it does:** Splits documents into 120-word overlapping chunks (`25`-word overlap), embeds them locally with `BAAI/bge-small-en-v1.5`, stores normalized vectors in FAISS, retrieves top 3 chunks, and answers with source citations.
- **Verified result:** Answered *"What services and pricing bands are offered?"* in **1,624 ms** (`12` chunks indexed), citing `04_services_and_pricing.md` (`0.637`, `0.590`).
- **Key lesson:** Asking *"What RAG projects are documented?"* missed a file titled *"Case Study"* — classic vocabulary mismatch that motivates HyDE. Switching from raw character slicing to word windows prevented mid-word cuts.

### 02 · Multimodal RAG — Beyond Text
- **What it does:** Projects both short text chunks (`55` words) and PNG/JPG visuals into **one shared 512-dim CLIP space** (`Qdrant/clip-ViT-B-32-text` & `Qdrant/clip-ViT-B-32-vision`) inside FAISS. Supports both text queries and `--image <path>` queries.
- **Verified result:**
  - Image query (`rag_architecture_diagram.png`): **3,103 ms** — retrieved similar visuals (`1.000`, `0.857`, `0.705`) and crossed modalities to `05_rag_engineering_notes.md` (`0.301`).
  - Text query (*"Show me architecture diagrams and RAG trade-offs"*): **4,471 ms** — returned both text notes (`0.815`, `0.814`) and matching diagrams (`0.263`, `0.250`).
- **Key lesson:** We hit the real **CLIP modality gap** — text-to-text cosine scores (`~0.81`) drowned out text-to-image scores (`~0.26–0.30`). Selecting **top-2 per modality** fixed cross-modal recall immediately. CLIP also caps text around `77` tokens, so keeping chunks short matters.

### 03 · HyDE — Hypothetical Document Embeddings
- **What it does:** Drafts a temporary doc-style answer first, embeds **that draft** instead of the raw question, searches FAISS for real matching passages, discards the draft, and answers strictly from the real files.
- **Verified result:** Ran *"What RAG projects and results are documented?"* in **3,587 ms**, matching `04_services_and_pricing.md` (`0.791`) and `05_rag_engineering_notes.md` (`0.772`, `0.744`).
- **Key lesson:** Better recall on vague queries comes at roughly **2× latency** because of the extra draft LLM call. Instructing the final prompt to ignore the draft prevents invented facts from leaking in.

### 04 · Corrective RAG — Graded Retrieval
- **What it does:** Retrieves local FAISS chunks first, grades them as `CORRECT`, `AMBIGUOUS`, or `INCORRECT`, and falls back to live zero-key **DuckDuckGo (`ddgs`)** search whenever local evidence is weak.
- **Verified result:** Ran *"What is Model Context Protocol (MCP) in AI agents?"* in **2,519 ms** (`CORRECT`, local scores `0.666`, `0.652`, `0.649`).
- **Key lesson:** Brief keyword mentions can fool a simple grader — *"MCP"* appeared once in a skills list without a definition, yet the grader still returned `CORRECT`. Stricter grading rubrics matter when accuracy is critical.

### 05 · Graph RAG — Connected Facts
- **What it does:** Extracts `(subject, relation, object)` triples from each document into a directed **`NetworkX`** graph, matches query keywords to anchor entities, walks **2 hops** outward, and answers strictly from the connected relationships.
- **Verified result:** Built **74 entities and 39 links** and answered *"How do Jai's skills connect to the RAG projects and services?"* in **10,613 ms**.
- **Key lesson:** Pure Python `NetworkX` makes every node and edge inspectable without provisioning Neo4j. Inconsistent entity naming splits nodes, and upfront extraction makes caching important at scale (we also added HTTP 429 retry backoff for Groq free tier).

### 06 · Hybrid RAG — Vectors + Graph
- **What it does:** Runs **FAISS vector search** (`Context 1`: exact text passages) and **`NetworkX` graph search** (`Context 2`: linked entity relationships), then merges both into a single grounded prompt.
- **Verified result:** Answered *"Which case study metrics and connected skills support a RAG audit proposal?"* in **8,130 ms**, combining pricing/evaluation passages (`04_services_and_pricing.md` `0.728`, `05_rag_engineering_notes.md` `0.672`) with graph links like `4.2 min -> 18s` from `02_project_ecommerce_rag.md`.
- **Key lesson:** Vectors excel at verbatim stats while graphs capture cross-document connections. Clearly labeling both context blocks keeps citations clean.

### 07 · Adaptive RAG — Cost-Aware Question Routing
- **What it does:** Classifies each incoming query as `SIMPLE` (no search), `MODERATE` (single FAISS search), or `COMPLEX` (splits into 2 focused sub-queries, deduplicates chunks), and logs total token spend.
- **Verified result:** Routed *"Compare the e-commerce RAG project results with the pricing bands and brand voice rules."* to **`COMPLEX`** in **3,565 ms**, pulling all 3 relevant docs (`02_project_ecommerce_rag.md`, `04_services_and_pricing.md`, `06_brand_voice.md`) using **1,934 total tokens**.
- **Key lesson:** Splitting multi-part questions improves retrieval coverage, and deduplicating chunks across sub-queries prevents wasted tokens. The router itself adds one small call, so it pays off most on mixed real traffic.

### 08 · Agentic RAG — Plans & Tools
- **What it does:** Runs a bounded **ReAct loop (max 3 steps)** where an LLM planner inspects memory and picks between 3 tools (`search_notes`, `search_web`, `show_catalog`) or `FINISH`, then synthesizes a cited final report.
- **Verified result:** Answered *"Compare our local RAG offerings with what FAISS is used for in industry."* in **10,208 ms** using this autonomous trace:
  1. `search_web(FAISS industry use cases and applications)` → `faiss.ai`, `geeksforgeeks.org`, `aiopsschool.com`
  2. `search_notes(local RAG offerings details)` → `04_services_and_pricing.md`
  3. `search_notes(Compare our local RAG offerings with what FAISS is used for in industry.)`
- **Key lesson:** Naming a tool `list_files` caused `gpt-oss-120b` to emit a native function call (`400 tool_use_failed`) instead of plain JSON; renaming it to `show_catalog` fixed it cleanly. Hard step caps prevent runaway loops.

---

## Repository Structure

```text
RAG_Models_architectures/
├── Naive_RAG/naive_rag.py
├── Multimodal_RAG/multimodal_rag.py
├── HyDE/hyde.py
├── Corrective_RAG/corrective_rag.py
├── graph_RAG/graph_rag.py
├── Hybrid_RAG/hybrid_rag.py
├── Adaptive_RAG/adaptive_rag.py
├── Agentic_RAG/agentic_rag.py
├── data/seed/
│   ├── 01_profile_and_skills.md ... 06_brand_voice.md
│   └── visuals/ (3 sample PNG diagrams)
├── frontend/                  # Minimal Vite + React 8-card showcase
├── .env.example
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Setup Environment
```bash
python -m venv venv
venv\Scripts\activate          # Windows (or: source venv/bin/activate)
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your free [Groq API key](https://console.groq.com/keys):
```env
GROQ_API_KEY=your_groq_key_here
GROQ_MODEL=openai/gpt-oss-120b
```
*(No paid API key or cloud database needed. Embeddings run locally via `fastembed`.)*

### 2. Run Any Architecture
```bash
python Naive_RAG/naive_rag.py "What services and pricing bands are offered?"
python Multimodal_RAG/multimodal_rag.py "Show me architecture diagrams and RAG trade-offs"
python Multimodal_RAG/multimodal_rag.py --image data/seed/visuals/rag_architecture_diagram.png
python HyDE/hyde.py "What RAG projects and results are documented?"
python Corrective_RAG/corrective_rag.py "What is Model Context Protocol (MCP) in AI agents?"
python graph_RAG/graph_rag.py "How do Jai's skills connect to the RAG projects and services?"
python Hybrid_RAG/hybrid_rag.py "Which case study metrics and connected skills support a RAG audit proposal?"
python Adaptive_RAG/adaptive_rag.py "Compare the e-commerce RAG project results with pricing bands."
python Agentic_RAG/agentic_rag.py "Compare our local RAG offerings with what FAISS is used for in industry."
```

### 3. Run the React Showcase Locally
```bash
npm --prefix frontend install
npm --prefix frontend run dev
```

To host the showcase for free on **Vercel**: import this repo and set **Root Directory** to `frontend`.

---

## Notes & Scope
- All **8 architectures** are standalone, human-readable learning implementations built on a small shared seed corpus (`6` docs + `3` images).
- First run downloads local ONNX embedding models once (~33 MB for `bge-small-en-v1.5`, larger for CLIP) and caches them locally.
- Multi-call scripts (`graph_RAG`, `Hybrid_RAG`, `Agentic_RAG`) include automatic HTTP `429` retry backoff for Groq free-tier rate limits.
- **No secrets** are committed (`.env` is gitignored).
