# RAG Models & Architectures

This repository implements **8 Retrieval-Augmented Generation (RAG) architectures** from scratch as standalone Python scripts on one shared knowledge base. It also includes a minimal React showcase with interactive flow diagrams and direct downloads for each script.

The goal is simple: understand the real trade-offs between RAG designs by building, running, and comparing all 8 without heavy frameworks or paid infrastructure.

## Summary & Verified Results

Every architecture ran live against the same sample corpus in [`data/seed/`](data/seed/) (`6` markdown files and `3` sample diagrams) using free-tier tools: local embeddings (`fastembed` and `CLIP ONNX`), `FAISS`, `NetworkX`, DuckDuckGo search (`ddgs`), and Groq (`openai/gpt-oss-120b`).

| # | Architecture | File | Stack | Runtime | Best Used When |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 01 | **Naive RAG** | [`Naive_RAG/naive_rag.py`](Naive_RAG/naive_rag.py) | `fastembed`, `FAISS`, Groq | 1.6 s | Answers sit in 1 to 2 direct passages |
| 02 | **Multimodal RAG** | [`Multimodal_RAG/multimodal_rag.py`](Multimodal_RAG/multimodal_rag.py) | Local `CLIP`, shared `FAISS`, Groq | 3.1 s img / 4.5 s txt | Evidence lives in diagrams, charts, or images |
| 03 | **HyDE** | [`HyDE/hyde.py`](HyDE/hyde.py) | Draft LLM, `FAISS`, Groq | 3.6 s | Questions use different wording than the docs |
| 04 | **Corrective RAG** | [`Corrective_RAG/corrective_rag.py`](Corrective_RAG/corrective_rag.py) | Grader, `FAISS`, DuckDuckGo | 2.5 s | Local docs may have gaps or outdated facts |
| 05 | **Graph RAG** | [`graph_RAG/graph_rag.py`](graph_RAG/graph_rag.py) | LLM triples, `NetworkX` (2-hop) | 10.6 s | Answers connect facts across multiple files |
| 06 | **Hybrid RAG** | [`Hybrid_RAG/hybrid_rag.py`](Hybrid_RAG/hybrid_rag.py) | `FAISS`, `NetworkX` | 8.1 s | Queries need both exact quotes and links |
| 07 | **Adaptive RAG** | [`Adaptive_RAG/adaptive_rag.py`](Adaptive_RAG/adaptive_rag.py) | Query router, `FAISS` | 3.6 s | Mixed easy and hard queries where cost matters |
| 08 | **Agentic RAG** | [`Agentic_RAG/agentic_rag.py`](Agentic_RAG/agentic_rag.py) | ReAct loop (max 3), 3 tools | 8.3 to 10.2 s | One search pass is not enough |

*Runtimes are warm-cache, single-query CPU measurements on a small demo corpus.*

## What Each Model Does & Key Lessons

### 01. Naive RAG
Splits documents into overlapping word chunks (`120` words, `25` overlap), stores vector embeddings in FAISS, retrieves the top 3 matches, and answers strictly with citations.
- **Result:** Answered a pricing and services query in `1.6 s`, citing `04_services_and_pricing.md` (`0.637`, `0.590`).
- **Lesson:** Asking about "RAG projects" missed a file titled "Case Study," showing classic vocabulary mismatch. Word-based chunking also prevented broken mid-word snippets.

### 02. Multimodal RAG
Places short text chunks (`55` words) and PNG/JPG diagrams into one shared 512-dimension CLIP space inside FAISS, supporting both text queries and image queries (`--image`).
- **Result:** Image lookup matched diagrams (`1.000`, `0.857`, `0.705`) and crossed over to `05_rag_engineering_notes.md` (`0.301`) in `3.1 s`. Text lookup returned both text and diagrams in `4.5 s`.
- **Lesson:** Raw search exposed the CLIP modality gap: text-to-text scored around `0.81` while text-to-image scored `0.26` to `0.30`, hiding images. Selecting the top 2 per modality fixed cross-modal recall.

### 03. HyDE (Hypothetical Document Embeddings)
Writes a short temporary answer first, embeds that draft instead of the raw question, searches FAISS for real chunks, discards the draft, and replies strictly from real files.
- **Result:** Completed in `3.6 s`, pulling `04_services_and_pricing.md` (`0.791`) and `05_rag_engineering_notes.md` (`0.772`, `0.744`).
- **Lesson:** Better recall on vague phrasing costs roughly 2x the latency of Naive RAG because of the extra draft call.

### 04. Corrective RAG
Retrieves local chunks, grades them as `CORRECT`, `AMBIGUOUS`, or `INCORRECT`, and falls back to live DuckDuckGo search when local evidence falls short.
- **Result:** Completed in `2.5 s` with local scores `0.666`, `0.652`, and `0.649`.
- **Lesson:** A single keyword mention in a skills list fooled the simple grader into returning `CORRECT` without a real definition. Empty DuckDuckGo responses also needed safe exception handling (`ddgs` v9 raises on zero results).

### 05. Graph RAG
Extracts `(subject, relation, object)` triples from each file into a directed `NetworkX` graph, locates anchor nodes matching the query, walks 2 hops outward, and answers from connected links.
- **Result:** Built `74` entities and `39` links and answered a cross-topic query in `10.6 s`.
- **Lesson:** Pure Python `NetworkX` makes graphs easy to inspect without extra databases. Entity naming consistency and caching matter because extraction uses one LLM call per file.

### 06. Hybrid RAG
Runs FAISS vector search for exact passages alongside `NetworkX` graph search for connected facts, then merges both contexts before calling the LLM.
- **Result:** Answered a proposal query in `8.1 s`, fusing service passages (`04_services_and_pricing.md`, `0.728`) with case study graph links (`4.2 min to 18 s` from `02_project_ecommerce_rag.md`).
- **Lesson:** Vectors capture exact metrics while graphs capture relationships across files. Keeping both context blocks clearly labeled improves citation accuracy.

### 07. Adaptive RAG
Classifies each question as `SIMPLE` (no search), `MODERATE` (one search), or `COMPLEX` (splits into 2 sub-queries and deduplicates results), printing total token spend.
- **Result:** Routed a multi-part comparison query to `COMPLEX`, pulled all 3 target documents (`02_project_ecommerce_rag.md`, `04_services_and_pricing.md`, `06_brand_voice.md`) in `3.6 s` using `1,934` total tokens.
- **Lesson:** Breaking up compound questions improves recall while deduplication avoids paying for repeated chunks.

### 08. Agentic RAG
Runs a bounded ReAct loop (maximum 3 steps) that checks memory and chooses between `search_notes`, `search_web`, `show_catalog`, or `FINISH` before synthesizing a cited answer.
- **Result:** Combined web sources (`faiss.ai`, `geeksforgeeks.org`) with local pricing notes in `10.2 s`. When web search returned no hits on a later test, it recovered cleanly using `search_notes` and finished in `8.3 s`.
- **Lesson:** Naming a tool `list_files` caused `gpt-oss-120b` to emit a native tool call error; renaming it to `show_catalog` kept planning in clean JSON. Hard step caps and safe web fallbacks prevent crashes and runaway loops.

## Engineering Highlights
- **Standalone clarity:** Each model sits in one readable Python file with no heavy orchestration framework.
- **Real failure handling:** Added HTTP `429` retry backoff for free-tier rate limits, safe `ddgs` exception handling, per-modality CLIP ranking, and bounded agent loops.
- **Zero-cost stack:** Everything runs locally or on free-tier APIs with no secrets committed.

## Repository Layout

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
├── frontend/
└── requirements.txt
```
