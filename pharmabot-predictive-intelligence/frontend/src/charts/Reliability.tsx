import { useWidth } from "./LineChart";

/** Predicted risk against how often the failure really came, on test robots. */
export function Reliability({ points }: { points: [number, number, number][] }) {
  const [ref, full] = useWidth<HTMLDivElement>();
  const w = Math.min(full, 420);
  const pad = { l: 46, r: 12, t: 10, b: 40 };
  const size = Math.max(0, w - pad.l - pad.r);
  return (
    <figure className="chart" ref={ref}>
      <figcaption><span>Predicted risk against observed failures <small>within 7 days, test robots</small></span></figcaption>
      {w > 0 && (
        <div className="plot" style={{ width: w }}>
          <svg width={w} height={size + pad.t + pad.b} role="img" aria-label="Calibration curve: points on the diagonal mean the risk can be taken literally">
            <g transform={`translate(${pad.l} ${pad.t})`}>
              {[0, 0.25, 0.5, 0.75, 1].map((t) => (
                <g key={t}>
                  <line className="grid" x1={0} x2={size} y1={size * (1 - t)} y2={size * (1 - t)} />
                  <text x={-7} y={size * (1 - t) + 4} textAnchor="end">{100 * t}%</text>
                  <text x={t * size} y={size + 17} textAnchor={t === 1 ? "end" : "middle"}>{100 * t}%</text>
                </g>
              ))}
              <line className="threshold" x1={0} y1={size} x2={size} y2={0} />
              <path d={`M${points.map(([p, o]) => `${p * size} ${size * (1 - o)}`).join("L")}`} fill="none" stroke="var(--s1)" strokeWidth={2} />
              {points.map(([p, o, n]) => (
                <circle key={p} cx={p * size} cy={size * (1 - o)} r={4.5} fill="var(--s1)" stroke="#fff" strokeWidth={2}>
                  <title>{`Predicted ${(100 * p).toFixed(0)}%, observed ${(100 * o).toFixed(0)}%, ${n} estimates`}</title>
                </circle>
              ))}
              <text x={size / 2} y={size + 35} textAnchor="middle">Predicted risk</text>
              <text x={8} y={12}>Observed</text>
            </g>
          </svg>
        </div>
      )}
    </figure>
  );
}
