import { useState } from "react";

const STEPS = [
  {
    id: "docs",
    num: "01",
    label: "Your Notes",
    fn: "load_documents()",
    plain: "Reads your .md and .txt files into memory.",
    x: 20,
    tone: "ink"
  },
  {
    id: "chunk",
    num: "02",
    label: "Split by Words",
    fn: "chunk_words()",
    plain: "Breaks long text into 120-word pieces with a 25-word overlap so ideas stay intact.",
    x: 214,
    tone: "cobalt"
  },
  {
    id: "index",
    num: "03",
    label: "Store in FAISS",
    fn: "build_index()",
    plain: "Converts every piece into meaning-vectors so similar ideas sit close together.",
    x: 408,
    tone: "cobalt"
  },
  {
    id: "search",
    num: "04",
    label: "Find Top 3",
    fn: "retrieve()",
    plain: "Matches your question to the 3 closest chunks instead of sending every file.",
    x: 602,
    tone: "amber"
  },
  {
    id: "answer",
    num: "05",
    label: "Cited Answer",
    fn: "ask_llm()",
    plain: "Hands only those 3 chunks to the AI and asks it to answer strictly from them.",
    x: 796,
    tone: "teal"
  }
];

const PALETTE = {
  ink: { fill: "#0F172A", stroke: "#0F172A", title: "#FFFFFF", sub: "#CBD5E1" },
  cobalt: { fill: "#EFF6FF", stroke: "#2563EB", title: "#1E3A8A", sub: "#3B82F6" },
  amber: { fill: "#FFF7ED", stroke: "#F97316", title: "#9A3412", sub: "#EA580C" },
  teal: { fill: "#F0FDFA", stroke: "#0D9488", title: "#134E4A", sub: "#0F766E" }
};

export default function ArchitectureDiagram() {
  const [active, setActive] = useState(STEPS[0]);

  return (
    <div className="diagram-card">
      <div className="diagram-top">
        <span className="eyebrow">Working Architecture</span>
        <span className="diagram-caption">Click or hover a step</span>
      </div>

      <div className="diagram-scroll">
        <svg viewBox="0 0 976 146" className="diagram-svg" role="img" aria-label="Naive RAG 5-step workflow">
          <defs>
            <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
              <path d="M 0 0 L 10 5 L 0 10 z" fill="#94A3B8" />
            </marker>
          </defs>

          {STEPS.slice(0, -1).map((step, i) => {
            const next = STEPS[i + 1];
            return (
              <line
                key={step.id}
                x1={step.x + 160}
                y1="72"
                x2={next.x - 4}
                y2="72"
                stroke="#94A3B8"
                strokeWidth="2.2"
                markerEnd="url(#arr)"
              />
            );
          })}

          {STEPS.map((step) => {
            const colors = PALETTE[step.tone];
            const isSelected = active.id === step.id;
            return (
              <g
                key={step.id}
                transform={`translate(${step.x}, 24)`}
                onMouseEnter={() => setActive(step)}
                onClick={() => setActive(step)}
                style={{ cursor: "pointer" }}
              >
                <rect
                  width="160"
                  height="96"
                  rx="14"
                  fill={colors.fill}
                  stroke={colors.stroke}
                  strokeWidth={isSelected ? 3 : 1.6}
                />
                <text x="80" y="29" textAnchor="middle" fill={colors.sub} fontSize="11" fontWeight="700">
                  STEP {step.num}
                </text>
                <text x="80" y="54" textAnchor="middle" fill={colors.title} fontSize="15" fontWeight="700">
                  {step.label}
                </text>
                <text x="80" y="76" textAnchor="middle" fill={colors.sub} fontSize="11" fontWeight="500">
                  {step.fn}
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      <div className="step-explain">
        <span className="mono-badge">{active.fn}</span>
        <p>{active.plain}</p>
      </div>
    </div>
  );
}
