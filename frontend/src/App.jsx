import { useState } from "react";
import ArchitectureDiagram from "./components/ArchitectureDiagram";
import { MODELS } from "./data/models";

const GITHUB_REPO = "https://github.com/jai050803/RAG_Models_architectures";

export default function App() {
  const [activeId, setActiveId] = useState("overview");
  const model = MODELS.find((m) => m.id === activeId);

  return (
    <div className="page-wrap">
      <header className="topbar">
        <button type="button" className="brand" onClick={() => setActiveId("overview")}>
          <span className="brand-dot" />
          <strong>RAG Lab</strong>
        </button>

        <nav className="nav-actions">
          {model && (
            <button type="button" className="btn-link btn-plain" onClick={() => setActiveId("overview")}>
              All 8 Models
            </button>
          )}
          <a href={GITHUB_REPO} target="_blank" rel="noreferrer" className="btn-link">
            GitHub
          </a>
          {model && (
            <a href={model.file} download={model.fileName} className="btn-primary">
              Download .py
            </a>
          )}
        </nav>
      </header>

      <main className="container">
        {!model ? (
          <>
            <section className="gallery-hero">
              <span className="eyebrow">8 Architectures · Standalone Python</span>
              <h1>Learn every RAG pattern simply, one clean file at a time.</h1>
              <p>
                Click any card to see how it works in plain English, inspect the flow diagram, read what we actually learned, and download the standalone Python script.
              </p>
            </section>

            <section className="gallery-grid">
              {MODELS.map((item) => (
                <article key={item.id} className="gallery-card">
                  <button type="button" className="card-body-btn" onClick={() => setActiveId(item.id)}>
                    <div className="card-head">
                      <span className="num-label">{item.num} / 08</span>
                      <span className="mini-tag">{item.tag}</span>
                    </div>
                    <h2>{item.name}</h2>
                    <p>{item.summary}</p>
                  </button>
                  <div className="card-actions">
                    <button type="button" className="card-link" onClick={() => setActiveId(item.id)}>
                      See architecture -&gt;
                    </button>
                    <a href={item.file} download={item.fileName} className="card-dl">
                      {item.fileName}
                    </a>
                  </div>
                </article>
              ))}
            </section>
          </>
        ) : (
          <>
            <section className="hero">
              <div className="hero-text">
                <button type="button" className="back-btn" onClick={() => setActiveId("overview")}>
                  &lt;- All 8 Models
                </button>
                <span className="eyebrow">{model.num} / 08 · {model.tag}</span>
                <h1>{model.headline}</h1>
                <p>{model.lead}</p>
                <div className="hero-buttons">
                  <a href={model.file} download={model.fileName} className="btn-primary btn-lg">
                    Download {model.fileName}
                  </a>
                  <a href={model.githubFile} target="_blank" rel="noreferrer" className="btn-outline btn-lg">
                    View on GitHub
                  </a>
                </div>
              </div>

              <div className="compare-card">
                <div className="compare-row muted-row">
                  <span className="cmp-label">{model.badLabel}</span>
                  <span className="cmp-flow">{model.badFlow}</span>
                </div>
                <div className="compare-row good-row">
                  <span className="cmp-label">{model.goodLabel}</span>
                  <span className="cmp-flow">{model.goodFlow}</span>
                </div>
                <div className="mini-stats">
                  {model.stats.map((stat) => (
                    <div key={stat.label}>
                      <strong>{stat.value}</strong>
                      <span>{stat.label}</span>
                    </div>
                  ))}
                </div>
              </div>
            </section>

            <section>
              <ArchitectureDiagram steps={model.steps} title={model.diagramTitle} />
            </section>

            <section className="section-block">
              <div className="section-head">
                <span className="eyebrow">How It Works</span>
                <h2>Three simple ideas, zero jargon</h2>
              </div>
              <div className="three-col">
                {model.simpleSteps.map((item) => (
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
                {model.learnings.map((item) => (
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
                <h3>Run {model.name} yourself in under a minute</h3>
                <p>{model.ctaSub}</p>
              </div>
              <div className="hero-buttons">
                <a href={model.file} download={model.fileName} className="btn-primary">
                  Download {model.fileName}
                </a>
                <a href={GITHUB_REPO} target="_blank" rel="noreferrer" className="btn-outline">
                  Open GitHub
                </a>
              </div>
            </section>
          </>
        )}
      </main>

      <footer className="footer">
        <span>RAG Models &amp; Architectures · Built by jai050803</span>
        <a href={GITHUB_REPO} target="_blank" rel="noreferrer">github.com/jai050803/RAG_Models_architectures</a>
      </footer>
    </div>
  );
}
