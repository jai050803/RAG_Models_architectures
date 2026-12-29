const GITHUB_REPO = "https://github.com/jai050803/RAG_Models_architectures";

export const MODELS = [
  {
    id: "naive",
    num: "01",
    name: "Naive RAG",
    tag: "The Baseline",
    summary: "Split notes, match the closest 3 chunks, and answer with proof.",
    file: "./naive_rag.py",
    fileName: "naive_rag.py",
    githubFile: `${GITHUB_REPO}/blob/main/Naive_RAG/naive_rag.py`,
    headline: "Like giving an AI an open book before asking a question.",
    lead: "Naive RAG stops an AI from guessing blindly. Before it replies, it looks up the most relevant paragraphs from your own notes and quotes them right back.",
    badLabel: "Normal AI",
    badFlow: "Question -> Memory -> Guess",
    goodLabel: "Naive RAG",
    goodFlow: "Question -> Your Notes -> Cited Answer",
    stats: [
      { value: "1", label: "Python file" },
      { value: "1.6s", label: "End-to-end" },
      { value: "$0", label: "Cloud cost" }
    ],
    diagramTitle: "Naive RAG · 5-Step Flow",
    steps: [
      { id: "docs", num: "01", label: "Your Notes", fn: "load_documents()", plain: "Reads your .md and .txt files into memory.", tone: "ink" },
      { id: "chunk", num: "02", label: "Split by Words", fn: "chunk_words()", plain: "Breaks long text into 120-word pieces with 25-word overlap so ideas stay intact.", tone: "cobalt" },
      { id: "index", num: "03", label: "Store in FAISS", fn: "build_index()", plain: "Converts every piece into meaning-vectors so similar ideas sit close together.", tone: "cobalt" },
      { id: "search", num: "04", label: "Find Top 3", fn: "retrieve()", plain: "Matches your question to the 3 closest chunks instead of sending every file.", tone: "amber" },
      { id: "answer", num: "05", label: "Cited Answer", fn: "ask_llm()", plain: "Hands only those 3 chunks to the AI and asks it to answer strictly from them.", tone: "teal" }
    ],
    simpleSteps: [
      { num: "1", title: "Prepare the book", text: "Long notes are broken into small overlapping word chunks so nothing gets cut in half." },
      { num: "2", title: "Bookmark by meaning", text: "Each chunk becomes a vector number list inside FAISS so related ideas sit near each other." },
      { num: "3", title: "Answer with receipts", text: "The AI reads only the top 3 matching chunks and cites the exact filenames." }
    ],
    learnings: [
      { tag: "Lesson #1", title: "Wording changes what gets found", text: "Asking about \"RAG projects\" missed a file titled \"Case Study.\" That showed us why wording mismatch matters." },
      { tag: "Lesson #2", title: "Never cut mid-word", text: "Character slicing broke sentences in half. Word windows with overlap immediately made every snippet readable." },
      { tag: "Lesson #3", title: "Simple and free can be fast", text: "Local fastembed, FAISS, and Groq's free tier answered in about 1.6 seconds with zero cloud database." }
    ],
    ctaSub: "One clean file. Drop in your notes, add a free Groq key, and run."
  },
  {
    id: "multimodal",
    num: "02",
    name: "Multimodal RAG",
    tag: "Beyond Text",
    summary: "Put images and text in one map so photos can find paragraphs.",
    file: "./multimodal_rag.py",
    fileName: "multimodal_rag.py",
    githubFile: `${GITHUB_REPO}/blob/main/Multimodal_RAG/multimodal_rag.py`,
    headline: "Like teaching a librarian to search pictures and notes together.",
    lead: "Multimodal RAG stores diagrams, charts, and paragraphs in one shared memory space — so a text question finds a diagram, and a photo finds matching text.",
    badLabel: "Text-Only RAG",
    badFlow: "Skips charts, diagrams, and screenshots",
    goodLabel: "Multimodal RAG",
    goodFlow: "Text OR Image -> Shared Space -> Answer",
    stats: [
      { value: "512", label: "Shared dims" },
      { value: "CLIP", label: "Local ONNX" },
      { value: "$0", label: "Cloud cost" }
    ],
    diagramTitle: "Multimodal RAG · Shared CLIP Space",
    steps: [
      { id: "load", num: "01", label: "Docs + Images", fn: "load_items()", plain: "Collects both short text chunks and PNG/JPG diagrams from your folder.", tone: "ink" },
      { id: "embed", num: "02", label: "CLIP Encoders", fn: "build_shared_index()", plain: "Maps words and images into the exact same 512-number space.", tone: "cobalt" },
      { id: "store", num: "03", label: "Shared FAISS", fn: "IndexFlatIP", plain: "Holds images and text side-by-side in one searchable index.", tone: "cobalt" },
      { id: "match", num: "04", label: "Cross-Search", fn: "retrieve()", plain: "Picks top 2 text and top 2 image matches for either a question or --image.", tone: "amber" },
      { id: "reply", num: "05", label: "Grounded Reply", fn: "ask_llm()", plain: "Synthesizes an answer citing both written notes and matching visual files.", tone: "teal" }
    ],
    simpleSteps: [
      { num: "1", title: "One shared language", text: "CLIP translates both text and pictures into the same 512-number coordinate map." },
      { num: "2", title: "Search either way", text: "Type a question to pull diagrams, or pass a diagram to uncover related notes." },
      { num: "3", title: "Balance both types", text: "Fetching top 2 per type prevents text scores from hiding relevant diagrams." }
    ],
    learnings: [
      { tag: "Lesson #1", title: "CLIP text windows are short", text: "CLIP caps input around 77 tokens, so shrinking chunks to 55 words kept meaning intact." },
      { tag: "Lesson #2", title: "We hit the real modality gap", text: "Text-to-text scored ~0.81 while text-to-image scored ~0.26–0.30. Per-modality picking fixed it immediately." },
      { tag: "Lesson #3", title: "Search vs. vision are separate", text: "Even without a vision LLM key, local CLIP handles cross-modal search in ~3 seconds." }
    ],
    ctaSub: "Supports both text queries and --image lookups with free local CLIP + FAISS."
  },
  {
    id: "hyde",
    num: "03",
    name: "HyDE",
    tag: "Hypothetical Draft",
    summary: "Write a rough answer first, then search with that draft.",
    file: "./hyde.py",
    fileName: "hyde.py",
    githubFile: `${GITHUB_REPO}/blob/main/HyDE/hyde.py`,
    headline: "Answers look like real documents; short questions do not.",
    lead: "When a question is short or casual, searching directly can miss great docs. HyDE drafts a temporary answer first, searches with that draft, throws the draft away, and replies using only real files.",
    badLabel: "Direct Search",
    badFlow: "Short Question -> Sometimes misses real docs",
    goodLabel: "HyDE Search",
    goodFlow: "Draft Answer -> Better Matches -> Real Answer",
    stats: [
      { value: "2x", label: "LLM calls" },
      { value: "3.6s", label: "Measured" },
      { value: "$0", label: "Cloud cost" }
    ],
    diagramTitle: "HyDE · 5-Step Flow",
    steps: [
      { id: "q", num: "01", label: "Your Question", fn: "main()", plain: "Takes your short or casually phrased question.", tone: "ink" },
      { id: "d", num: "02", label: "Temp Draft", fn: "draft_hypothetical_answer()", plain: "Asks the AI to write a short doc-style excerpt answering the question.", tone: "amber" },
      { id: "e", num: "03", label: "Search w/ Draft", fn: "retrieve_with_draft()", plain: "Embeds the draft instead of the raw question to find real matching chunks.", tone: "cobalt" },
      { id: "r", num: "04", label: "Drop Draft", fn: "answer_from_hits()", plain: "Discards the made-up draft completely and keeps only real cited chunks.", tone: "cobalt" },
      { id: "a", num: "05", label: "Final Answer", fn: "ask_groq()", plain: "Answers strictly from your real files using the improved search results.", tone: "teal" }
    ],
    simpleSteps: [
      { num: "1", title: "Sketch a look-alike", text: "The AI drafts what a good answer paragraph would probably sound like." },
      { num: "2", title: "Match paragraph to paragraph", text: "Searching with a paragraph lands much closer to real technical notes than a short question." },
      { num: "3", title: "Throw the sketch away", text: "The final answer only trusts your actual saved files — never the rough draft." }
    ],
    learnings: [
      { tag: "Lesson #1", title: "Noticeably stronger recall", text: "On vague questions, embedding a draft pulled real case studies that raw questions completely missed." },
      { tag: "Lesson #2", title: "Extra speed & token cost", text: "Generating the temporary draft roughly doubles latency (~3.6s vs ~1.6s for Naive RAG)." },
      { tag: "Lesson #3", title: "Draft discipline matters", text: "Prompting the final step to ignore the draft keeps invented details out of the real answer." }
    ],
    ctaSub: "Compare directly against Naive RAG on the exact same notes folder."
  },
  {
    id: "corrective",
    num: "04",
    name: "Corrective RAG",
    tag: "Graded Retrieval",
    summary: "Check if local hits are good enough, and search the web if not.",
    file: "./corrective_rag.py",
    fileName: "corrective_rag.py",
    githubFile: `${GITHUB_REPO}/blob/main/Corrective_RAG/corrective_rag.py`,
    headline: "Like double-checking your notes before trusting them.",
    lead: "Corrective RAG grades every local match before answering. If your files look solid it answers locally; if they look shaky or outdated, it searches DuckDuckGo for backup.",
    badLabel: "Blind Retrieval",
    badFlow: "Weak local notes -> Confident wrong answer",
    goodLabel: "Corrective RAG",
    goodFlow: "Grade Hits -> Web Fallback if needed -> Answer",
    stats: [
      { value: "3", label: "Grade labels" },
      { value: "2.5s", label: "Measured" },
      { value: "$0", label: "No web key" }
    ],
    diagramTitle: "Corrective RAG · 5-Step Flow",
    steps: [
      { id: "l", num: "01", label: "Local Search", fn: "search_local()", plain: "Finds the top 3 closest chunks inside your local FAISS index.", tone: "ink" },
      { id: "g", num: "02", label: "Grade Quality", fn: "grade_chunks()", plain: "Labels the local chunks as CORRECT, AMBIGUOUS, or INCORRECT.", tone: "amber" },
      { id: "w", num: "03", label: "Web Fallback", fn: "search_web()", plain: "Calls free DuckDuckGo search whenever local docs fall short.", tone: "cobalt" },
      { id: "m", num: "04", label: "Blend Evidence", fn: "generate_answer()", plain: "Uses local hits, web hits, or both depending on the grader verdict.", tone: "cobalt" },
      { id: "a", num: "05", label: "Verified Reply", fn: "ask_groq()", plain: "Writes a grounded reply citing exact local filenames or live web URLs.", tone: "teal" }
    ],
    simpleSteps: [
      { num: "1", title: "Search at home first", text: "Always checks your own trusted files before looking outside." },
      { num: "2", title: "Pause and grade", text: "A quick check decides whether those passages actually answer the question." },
      { num: "3", title: "Fill gaps online", text: "Only when notes fall short does it fetch fresh backup snippets from the web." }
    ],
    learnings: [
      { tag: "Lesson #1", title: "Keyword mentions fool graders", text: "When \"MCP\" appeared once in a skills list with no definition, the grader still marked it CORRECT." },
      { tag: "Lesson #2", title: "Zero-key web search works", text: "DuckDuckGo via ddgs gave clean fallback snippets without needing another paid search API." },
      { tag: "Lesson #3", title: "Stricter rubrics beat vibes", text: "Asking if chunks fully define the answer — not just mention it — makes grading far sharper." }
    ],
    ctaSub: "Uses free local FAISS plus zero-key DuckDuckGo web fallback."
  },
  {
    id: "graph",
    num: "05",
    name: "Graph RAG",
    tag: "Connected Facts",
    summary: "Map facts as linked dots, then follow the connections.",
    file: "./graph_rag.py",
    fileName: "graph_rag.py",
    githubFile: `${GITHUB_REPO}/blob/main/graph_RAG/graph_rag.py`,
    headline: "Like a detective board connecting clues with red string.",
    lead: "Some answers do not sit in one paragraph — they live in how facts connect across files. Graph RAG turns notes into entities and relationships, then walks the links.",
    badLabel: "Flat Chunks",
    badFlow: "Misses chains connecting 3+ documents",
    goodLabel: "Graph RAG",
    goodFlow: "Entities -> Follow Links -> Connected Answer",
    stats: [
      { value: "2-hop", label: "Walk depth" },
      { value: "10.6s", label: "Measured" },
      { value: "$0", label: "No graph DB" }
    ],
    diagramTitle: "Graph RAG · 5-Step Flow",
    steps: [
      { id: "e", num: "01", label: "Read Docs", fn: "extract_triples()", plain: "Extracts (subject, relation, object) facts from each markdown file.", tone: "ink" },
      { id: "b", num: "02", label: "Build Graph", fn: "build_graph()", plain: "Stores entities as nodes and relationships as directed NetworkX edges.", tone: "cobalt" },
      { id: "a", num: "03", label: "Find Anchors", fn: "find_subgraph_facts()", plain: "Matches keywords in your question to starting nodes in the graph.", tone: "amber" },
      { id: "w", num: "04", label: "Walk 2 Hops", fn: "out_edges / in_edges", plain: "Collects neighboring links to gather cross-document context.", tone: "cobalt" },
      { id: "r", num: "05", label: "Explain Paths", fn: "answer_from_graph()", plain: "Answers strictly by following the linked facts and citing source files.", tone: "teal" }
    ],
    simpleSteps: [
      { num: "1", title: "Turn sentences into links", text: "Pulls simple triples like Project -> uses -> FAISS from plain text." },
      { num: "2", title: "Connect across files", text: "Shared names stitch separate notes into one connected network." },
      { num: "3", title: "Follow the trail", text: "Starts at matching words and steps outward to uncover indirect relationships." }
    ],
    learnings: [
      { tag: "Lesson #1", title: "NetworkX beats heavy DBs for learning", text: "You can inspect every node and edge in pure Python without provisioning Neo4j first." },
      { tag: "Lesson #2", title: "Entity names need consistency", text: "If one doc says \"Jai\" and another says \"AI Engineer,\" the graph treats them as two dots." },
      { tag: "Lesson #3", title: "Extraction takes the most time", text: "Building the graph upfront uses one LLM call per file, so caching it matters in real apps." }
    ],
    ctaSub: "Pure Python NetworkX graph — zero external database required."
  },
  {
    id: "hybrid",
    num: "06",
    name: "Hybrid RAG",
    tag: "Vectors + Graph",
    summary: "Search chunks and graph links together, then combine both.",
    file: "./hybrid_rag.py",
    fileName: "hybrid_rag.py",
    githubFile: `${GITHUB_REPO}/blob/main/Hybrid_RAG/hybrid_rag.py`,
    headline: "Best of both worlds: exact quotes plus connected clues.",
    lead: "Vector search finds exact numbers and passages; graph search finds how things relate. Hybrid RAG runs both and hands the AI a combined brief.",
    badLabel: "Single Method",
    badFlow: "Gets quotes OR links, rarely both",
    goodLabel: "Hybrid RAG",
    goodFlow: "Vector Hits + Graph Links -> Complete Answer",
    stats: [
      { value: "2", label: "Retrievers" },
      { value: "8.1s", label: "Measured" },
      { value: "$0", label: "Cloud cost" }
    ],
    diagramTitle: "Hybrid RAG · 5-Step Flow",
    steps: [
      { id: "c", num: "01", label: "Load Notes", fn: "load_chunks()", plain: "Prepares word chunks from your local markdown notes.", tone: "ink" },
      { id: "v", num: "02", label: "Vector Search", fn: "vector_search()", plain: "Fetches top 3 exact text passages with FAISS cosine similarity.", tone: "cobalt" },
      { id: "g", num: "03", label: "Graph Search", fn: "graph_search()", plain: "Matches connected entity relationships from the NetworkX graph.", tone: "amber" },
      { id: "f", num: "04", label: "Fuse Contexts", fn: "fuse_and_answer()", plain: "Places Vector Passages and Graph Links side-by-side in one prompt.", tone: "cobalt" },
      { id: "a", num: "05", label: "Rich Answer", fn: "ask_groq()", plain: "Blends exact stats with cross-document relationships cleanly.", tone: "teal" }
    ],
    simpleSteps: [
      { num: "1", title: "Pull exact passages", text: "FAISS grabs the wording, numbers, and metrics verbatim." },
      { num: "2", title: "Pull linked facts", text: "The graph catches how skills, projects, and outcomes connect." },
      { num: "3", title: "Merge before answering", text: "The AI sees both views together instead of missing half the story." }
    ],
    learnings: [
      { tag: "Lesson #1", title: "Complementary strengths", text: "Vectors caught pricing numbers clearly while the graph highlighted how skills tie to projects." },
      { tag: "Lesson #2", title: "Two indexes to maintain", text: "Hybrid gives richer context at the cost of syncing both chunks and graph edges." },
      { tag: "Lesson #3", title: "Context labels keep prompts clean", text: "Separating Context 1 and Context 2 helped the model cite both cleanly." }
    ],
    ctaSub: "Combines FAISS semantic search with NetworkX links in one readable file."
  },
  {
    id: "adaptive",
    num: "07",
    name: "Adaptive RAG",
    tag: "Question Routing",
    summary: "Judge difficulty first and spend only the search steps needed.",
    file: "./adaptive_rag.py",
    fileName: "adaptive_rag.py",
    githubFile: `${GITHUB_REPO}/blob/main/Adaptive_RAG/adaptive_rag.py`,
    headline: "Do not call a full research team for a simple question.",
    lead: "Easy and hard questions arrive together. Adaptive RAG classifies each question first: skip search for trivial prompts, search once for normal ones, and split complex ones into sub-queries.",
    badLabel: "One-Size-Fits-All",
    badFlow: "Every question pays full retrieval cost",
    goodLabel: "Adaptive RAG",
    goodFlow: "Classify -> Right-Sized Path -> Lower Cost",
    stats: [
      { value: "3", label: "Routes" },
      { value: "3.6s", label: "Measured" },
      { value: "$0", label: "Cloud cost" }
    ],
    diagramTitle: "Adaptive RAG · 5-Step Flow",
    steps: [
      { id: "q", num: "01", label: "Incoming Query", fn: "main()", plain: "Accepts anything from simple greetings to multi-doc comparisons.", tone: "ink" },
      { id: "r", num: "02", label: "Classify", fn: "classify_query()", plain: "Labels the prompt SIMPLE, MODERATE, or COMPLEX.", tone: "amber" },
      { id: "s", num: "03", label: "Route Search", fn: "search_once()", plain: "Skips retrieval, runs 1 FAISS lookup, or splits into 2 sub-queries.", tone: "cobalt" },
      { id: "m", num: "04", label: "Gather Context", fn: "seen dict", plain: "Deduplicates retrieved chunks when multiple sub-queries run.", tone: "cobalt" },
      { id: "a", num: "05", label: "Answer + Cost", fn: "total_tokens", plain: "Prints the final reply alongside the route taken and tokens spent.", tone: "teal" }
    ],
    simpleSteps: [
      { num: "1", title: "Measure effort first", text: "One tiny prompt decides how much digging the question deserves." },
      { num: "2", title: "Pick the cheapest good path", text: "Simple skips search, moderate searches once, complex breaks into parts." },
      { num: "3", title: "Track token savings", text: "Printing total tokens makes the speed and cost trade-off visible right away." }
    ],
    learnings: [
      { tag: "Lesson #1", title: "Splitting helps compound prompts", text: "Multi-part questions retrieve far better when split into 2 focused searches." },
      { tag: "Lesson #2", title: "Router overhead counts", text: "The classifier itself costs a small LLM call, so it shines most on mixed real traffic." },
      { tag: "Lesson #3", title: "Deduplicating prevents bloat", text: "Two sub-queries often hit the same chunk; keying by snippet saved wasted tokens." }
    ],
    ctaSub: "Shows the exact route chosen (SIMPLE / MODERATE / COMPLEX) and token count."
  },
  {
    id: "agentic",
    num: "08",
    name: "Agentic RAG",
    tag: "Plans & Tools",
    summary: "Plan steps, pick tools, check progress, and loop until ready.",
    file: "./agentic_rag.py",
    fileName: "agentic_rag.py",
    githubFile: `${GITHUB_REPO}/blob/main/Agentic_RAG/agentic_rag.py`,
    headline: "Like a junior researcher who decides where to look next.",
    lead: "Instead of following one fixed pipeline, Agentic RAG plans its own steps across 3 tools (local notes, web search, file listing), reads what came back, and stops once it has enough evidence.",
    badLabel: "Fixed Script",
    badFlow: "1 search -> Stops even when missing info",
    goodLabel: "Agentic RAG",
    goodFlow: "Plan -> Pick Tool -> Check -> Loop (max 3)",
    stats: [
      { value: "3", label: "Tools" },
      { value: "10.2s", label: "Measured" },
      { value: "$0", label: "Cloud cost" }
    ],
    diagramTitle: "Agentic RAG · ReAct Loop",
    steps: [
      { id: "g", num: "01", label: "User Goal", fn: "main()", plain: "Takes an open-ended research goal that spans multiple sources.", tone: "ink" },
      { id: "p", num: "02", label: "Plan Next", fn: "plan_next_action()", plain: "Reviews memory and outputs the next tool action or FINISH in JSON.", tone: "amber" },
      { id: "t", num: "03", label: "Run Tool", fn: "TOOLS[action]()", plain: "Picks search_notes, search_web (DuckDuckGo), or show_catalog.", tone: "cobalt" },
      { id: "m", num: "04", label: "Save Memory", fn: "memory.append()", plain: "Stores the tool result so the next loop sees what was learned.", tone: "cobalt" },
      { id: "a", num: "05", label: "Final Brief", fn: "ask_groq()", plain: "Stops on FINISH or after 3 steps and writes a cited final answer.", tone: "teal" }
    ],
    simpleSteps: [
      { num: "1", title: "Think before searching", text: "Looks at what it already knows and chooses the single best next tool." },
      { num: "2", title: "Combine multiple sources", text: "Can check the web on step 1, then match your local notes on step 2." },
      { num: "3", title: "Cap the loop for safety", text: "A hard 3-step limit prevents runaway loops and surprise API bills." }
    ],
    learnings: [
      { tag: "Lesson #1", title: "Tool names trigger native calls", text: "Naming a tool list_files made gpt-oss-120b try native function calling (400 error). Renaming it to show_catalog fixed it immediately." },
      { tag: "Lesson #2", title: "Clean JSON fallbacks save runs", text: "If the planner slips out of JSON format, falling back safely to search_notes avoids crashes." },
      { tag: "Lesson #3", title: "Slowest, but most flexible", text: "Multiple tool hops took ~10.2s — ideal only when one pass is genuinely not enough." }
    ],
    ctaSub: "Clean ReAct loop with local FAISS, DuckDuckGo web search, and file listing tools."
  }
];
