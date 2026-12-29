import ArchitectureDiagram from "./components/ArchitectureDiagram";

const GITHUB_REPO = "https://github.com/jai050803/RAG_Models_architectures";

const SIMPLE_STEPS = [
  {
    num: "1",
    title: "Prepare the book",
    text: "Long notes are broken into small overlapping word chunks so nothing important gets cut in half."
  },
  {
    num: "2",
    title: "Bookmark by meaning",
    text: "Each chunk is turned into a vector number list and stored in FAISS so related ideas sit together."
  },
  {
    num: "3",
    title: "Answer with receipts",
    text: "When you ask a question, the AI only reads the top 3 matching chunks and cites the exact file names."
  }
];

const LEARNINGS = [
  {
    tag: "Surprise #1",
    title: "Exact wording changes what gets found",
    text: "Asking about \"RAG projects\" missed a file titled \"Case Study.\" That simple miss showed us why Naive RAG struggles when users phrase questions differently from their notes."
  },
  {
    tag: "Surprise #2",
    title: "Cutting by characters breaks context",
    text: "Our first splitter sliced straight through words. Switching to 120-word chunks with a 25-word overlap immediately made every retrieved snippet clean and readable."
  },
  {
    tag: "Surprise #3",
    title: "Simple and free can still be fast",
    text: "We skipped cloud databases and paid APIs. One standalone Python file using local fastembed, FAISS, and Groq's free tier answered in about 1.6 seconds."
  }
];

export default function App() {
  return (
    <div className="page-wrap">
      <header className="topbar">
        <div className="brand">
          <span className="brand-dot" />
          <strong>Naive RAG</strong>
        </div>

        <nav className="nav-actions">
          <a href={GITHUB_REPO} target="_blank" rel="noreferrer" className="btn-link">
            GitHub Repo
          </a>
          <a href="./naive_rag.py" download="naive_rag.py" className="btn-primary">
            Download naive_rag.py
          </a>
        </nav>
      </header>

      <main className="container">
        <section className="hero">
          <div className="hero-text">
            <span className="eyebrow">01 / 08 · Plain-English Guide</span>
            <h1>Like giving an AI an open book before asking a question.</h1>
            <p>
              Naive RAG stops an AI from guessing blindly. Before it replies, it looks up the most relevant paragraphs from your own notes and quotes them right back.
            </p>
            <div className="hero-buttons">
              <a href="./naive_rag.py" download="naive_rag.py" className="btn-primary btn-lg">
                Download Python File
              </a>
              <a href={GITHUB_REPO} target="_blank" rel="noreferrer" className="btn-outline btn-lg">
                View on GitHub
              </a>
            </div>
          </div>

          <div className="compare-card">
            <div className="compare-row muted-row">
              <span className="cmp-label">Normal AI</span>
              <span className="cmp-flow">Question -&gt; Memory -&gt; Guess</span>
            </div>
            <div className="compare-row good-row">
              <span className="cmp-label">Naive RAG</span>
              <span className="cmp-flow">Question -&gt; Your Notes -&gt; Cited Answer</span>
            </div>
            <div className="mini-stats">
              <div><strong>1</strong><span>Python file</span></div>
              <div><strong>1.6s</strong><span>End-to-end</span></div>
              <div><strong>$0</strong><span>Cloud cost</span></div>
            </div>
          </div>
        </section>

        <section>
          <ArchitectureDiagram />
        </section>

        <section className="section-block">
          <div className="section-head">
            <span className="eyebrow">How It Works</span>
            <h2>Three simple ideas, zero jargon</h2>
          </div>
          <div className="three-col">
            {SIMPLE_STEPS.map((item) => (
              <article key={item.num} className="info-card">
                <span className="circle-num">{item.num}</span>
                <h3>{item.title}</h3>
                <p>{item.text}</p>
              </article>
            ))}
          </div>
        </section>

        <section className="section-block">
          <div className="section-head">
            <span className="eyebrow">Build Notes</span>
            <h2>What we understood while building it</h2>
          </div>
          <div className="three-col">
            {LEARNINGS.map((item) => (
              <article key={item.tag} className="learning-card">
                <span className="tag-pill">{item.tag}</span>
                <h3>{item.title}</h3>
                <p>{item.text}</p>
              </article>
            ))}
          </div>
        </section>

        <section className="cta-bar">
          <div>
            <h3>Run it yourself in under a minute</h3>
            <p>One clean file. Drop in your own notes, add a free Groq key, and run.</p>
          </div>
          <div className="hero-buttons">
            <a href="./naive_rag.py" download="naive_rag.py" className="btn-primary">
              Download naive_rag.py
            </a>
            <a href={GITHUB_REPO} target="_blank" rel="noreferrer" className="btn-outline">
              Open GitHub
            </a>
          </div>
        </section>
      </main>

      <footer className="footer">
        <span>RAG Models &amp; Architectures · Built by jai050803</span>
        <a href={GITHUB_REPO} target="_blank" rel="noreferrer">github.com/jai050803/RAG_Models_architectures</a>
      </footer>
    </div>
  );
}
