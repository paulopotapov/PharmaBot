import { useState } from "react";
import type { Component } from "../data/types";
import { useWidth } from "./LineChart";

/** Predicted against true remaining life on test robots. */
export function Scatter({ points, components, color }: {
  points: [number, number, number][]; components: Component[]; color: string;
}) {
  const [ref, full] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const w = Math.min(full, 420);
  const pad = { l: 46, r: 10, t: 10, b: 40 };
  const size = Math.max(0, w - pad.l - pad.r);
  const at = (v: number) => (v / 720) * size;
  const p = hover === null ? null : points[hover];
  return (
    <figure className="chart" ref={ref}>
      <figcaption><span>Predicted against true remaining life <small>hours, test robots</small></span></figcaption>
      {w > 0 && (
        <div className="plot" style={{ width: w }}>
          <svg width={w} height={size + pad.t + pad.b} role="img"
            aria-label="Scatter plot: points near the diagonal are accurate predictions"
            onPointerLeave={() => setHover(null)}
            onPointerMove={(e) => {
              const r = e.currentTarget.getBoundingClientRect();
              const mx = e.clientX - r.left - pad.l;
              const my = size - (e.clientY - r.top - pad.t);
              let best = -1;
              let d = 18;
              points.forEach(([a, b], i) => {
                const k = Math.hypot(at(a) - mx, at(b) - my);
                if (k < d) { d = k; best = i; }
              });
              setHover(best < 0 ? null : best);
            }}>
            <g transform={`translate(${pad.l} ${pad.t})`}>
              {[0, 240, 480, 720].map((t) => (
                <g key={t}>
                  <line className="grid" x1={0} x2={size} y1={size - at(t)} y2={size - at(t)} />
                  <text x={-7} y={size - at(t) + 4} textAnchor="end">{t}</text>
                  <text x={at(t)} y={size + 17} textAnchor={t === 720 ? "end" : "middle"}>{t}</text>
                </g>
              ))}
              <line className="threshold" x1={0} y1={size} x2={size} y2={0} />
              {points.map(([a, b], i) => (
                <circle key={i} cx={at(a)} cy={size - at(b)} r={i === hover ? 5.5 : 3.6} fill={color}
                  fillOpacity={i === hover ? 1 : 0.5} />
              ))}
              <text x={size / 2} y={size + 35} textAnchor="middle">True remaining life</text>
              <text x={8} y={12}>Predicted</text>
            </g>
          </svg>
          {p && (
            <div className="tip" style={{ left: Math.min(Math.max(pad.l + at(p[0]), 90), w - 90) }}>
              <small>{components[p[2]]?.label}</small>
              <div>True <strong>{p[0]} h</strong></div><div>Predicted <strong>{p[1]} h</strong></div>
            </div>
          )}
        </div>
      )}
    </figure>
  );
}
