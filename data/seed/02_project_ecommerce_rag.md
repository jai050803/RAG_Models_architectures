# Case Study: E-Commerce Knowledge Search RAG

## Problem
A mid-sized online retail support team spent over 4 minutes per ticket searching scattered product manuals, return policies, and warranty PDFs. Standard keyword search failed when customers phrased questions casually.

## Solution
Built a chunked semantic search and cited Q&A pipeline using dense embeddings, a vector database, and strict grounding prompts that always return the source policy snippet.

## Key Engineering Details
- Document parsing and recursive chunking with 500-token chunks and 80-token overlap
- Metadata filtering by product category and policy effective date
- Abstention guardrail instructing the model to decline answers when top similarity fell below threshold
- Query expansion experiments to bridge casual customer language and formal policy phrasing

## Results (Sample Benchmark Metrics)
- Reduced average policy lookup time from 4.2 minutes to 18 seconds
- Improved citation-backed answer accuracy from 61 percent to 89 percent on a 50-question test set
- Lowered repeated escalation tickets by 34 percent during a 4-week pilot
