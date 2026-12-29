import { useEffect, useState } from "react";

const X_POSITIONS = [20, 214, 408, 602, 796];

const PALETTE = {
  ink: { fill: "#0F172A", stroke: "#0F172A", title: "#FFFFFF", sub: "#CBD5E1" },
  cobalt: { fill: "#EFF6FF", stroke: "#2563EB", title: "#1E3A8A", sub: "#3B82F6" },
  amber: { fill: "#FFF7ED", stroke: "#F97316", title: "#9A3412", sub: "#EA580C" },
  teal: { fill: "#F0FDFA", stroke: "#0D9488", title: "#134E4A", sub: "#0F766E" }
};

export default function ArchitectureDiagram({ steps, title }) {
  const [active, setActive] = useState(steps[0]);

  useEffect(() => {
    setActive(steps[0]);
  }, [steps]);

  return (
    <div className="diagram-card">
      <div className="diagram-top">
        <span className="eyebrow">{title}</span>
        <span className="diagram-caption">Click or hover a step</span>
      </div>

      <div className="diagram-scroll">
        <svg viewBox="0 0 976 146" className="diagram-svg" role="img" aria-label={title}>
          <defs>
            <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
              <path d="M 0 0 L 10 5 L 0 10 z" fill="#94A3B8" />
            </marker>
          </defs>

          {steps.slice(0, -1).map((step, i) => (
            <line
              key={step.id}
              x1={X_POSITIONS[i] + 160}
              y1="72"
              x2={X_POSITIONS[i + 1] - 4}
              y2="72"
              stroke="#94A3B8"
              strokeWidth="2.2"
              markerEnd="url(#arr)"
            />
          ))}

          {steps.map((step, i) => {
            const colors = PALETTE[step.tone];
            const isSelected = active.id === step.id;
            return (
              <g
                key={step.id}
                transform={`translate(${X_POSITIONS[i]}, 24)`}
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
                <text x="80" y="54" textAnchor="middle" fill={colors.title} fontSize="14.5" fontWeight="700">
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
