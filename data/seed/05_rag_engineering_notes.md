# Engineering Notes: Practical RAG Trade-Offs

## When Naive RAG Fails
Naive RAG performs well when answers live in one or two direct passages. It struggles with vocabulary mismatch, outdated private docs, multi-hop questions across many files, images or charts, and mixed simple-plus-complex traffic where every query pays full retrieval cost.

## Architecture Selection Rules
- Use HyDE when user prompts are short or worded differently from technical source documents.
- Use Corrective RAG when stale or missing local documents make wrong answers costly and live web fallback is needed.
- Use Graph RAG when the answer depends on chains of relationships across entities in multiple documents.
- Use Hybrid RAG when queries need both exact numbers from text passages and relational context from connected entities.
- Use Adaptive RAG when easy and hard queries arrive together and minimizing token spend or latency matters.
- Use Multimodal RAG when critical evidence appears inside diagrams, charts, or screenshots.
- Use Agentic RAG with MCP tools when single-pass retrieval cannot gather enough evidence and iterative planning is acceptable.

## Evaluation Checklist
Always compare architectures on the same corpus and golden test set using five core metrics: faithfulness, context recall, answer relevancy, p50 and p95 latency, and estimated token cost per query.
