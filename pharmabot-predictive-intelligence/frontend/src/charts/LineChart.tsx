import { type ReactNode, useEffect, useId, useRef, useState } from "react";

export interface Series { key: string; label: string; color: string; values: (number | null)[] }
interface Props {
  title: string; unit: string; x: number[]; series: Series[];
  /** Shaded range between two arrays, for prediction intervals. */
  band?: { low: number[]; high: number[]; label: string };
  threshold?: { value: number; label: string };
  height?: number; domain?: [number, number | null]; step?: boolean;
  xLabel?: (x: number) => string; /** Allowed tick spacings, so labels fall on whole days or minutes. */ xSteps?: number[]; xTick?: (x: number) => string; empty?: string; note?: ReactNode;
}

function evenTicks(lo: number, hi: number, n: number, steps: number[]): number[] {
  const step = steps.find((s) => (hi - lo) / s <= n) ?? steps.at(-1)!;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) out.push(v === 0 ? 0 : v);
  return out;
}
export function ticks(lo: number, hi: number, n = 4): number[] {
  const span = hi - lo || 1;
  const raw = span / n;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((k) => k * mag).find((s) => s >= raw)!;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-6; v += step) out.push(Number(v.toPrecision(10)));
  return out;
}
export const short = (v: number) =>
  Math.abs(v) >= 10000 ? `${(v / 1000).toFixed(0)}k`
    : Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1).replace(/\.0$/, "")
      : v.toFixed(2).replace(/\.?0+$/, "") || "0";

export function useWidth<T extends HTMLElement>() {
  const ref = useRef<T>(null);
  const [width, setWidth] = useState(0);
  useEffect(() => {
    const o = new ResizeObserver(([e]) => setWidth(Math.round(e.contentRect.width)));
    o.observe(ref.current!);
    return () => o.disconnect();
  }, []);
  return [ref, width] as const;
}

export function LineChart({
  title, unit, x, series, band, threshold, height = 170, domain, step, empty, note, xSteps = [6, 12, 24, 48, 72, 96, 168, 336],
  xLabel = (v) => (v === 0 ? "now" : `${Math.round(-v)} h ago`),
  xTick = (v) => (v === 0 ? "now" : Math.abs(v) >= 48 || v % 24 === 0 ? `${Math.round(v / 24)} d` : `${v} h`),
}: Props) {
  const [ref, w] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const id = useId();
  const pad = { l: 42, r: 12, t: 10, b: 24 };
  const all = [...series.flatMap((s) => s.values), ...(band ? [...band.low, ...band.high] : [])]
    .filter((v): v is number => v !== null && Number.isFinite(v));
  if (threshold) all.push(threshold.value);
  let lo = domain?.[0] ?? Math.min(...all);
  let hi = domain?.[1] ?? Math.max(...all);
  if (hi - lo < 1e-9) hi = lo + 1;
  if (!domain) { const m = (hi - lo) * 0.08; lo = Math.min(...all) >= 0 ? Math.max(0, lo - m) : lo - m; hi += m; }
  else if (domain[1] === null) hi += (hi - lo) * 0.08;
  const x0 = x[0] ?? 0;
  const x1 = x.at(-1) ?? 1;
  const sx = (v: number) => pad.l + ((v - x0) / (x1 - x0 || 1)) * (w - pad.l - pad.r);
  const sy = (v: number) => pad.t + (1 - (v - lo) / (hi - lo)) * (height - pad.t - pad.b);
  const path = (values: (number | null)[]) => {
    let d = "";
    let pen = false;
    values.forEach((v, i) => {
      if (v === null) { pen = false; return; }
      const px = sx(x[i]).toFixed(1);
      const py = sy(v).toFixed(1);
      d += pen ? (step ? `H${px}V${py}` : `L${px} ${py}`) : `M${px} ${py}`;
      pen = true;
    });
    return d;
  };
  const move = (clientX: number, el: Element) => {
    const at = clientX - el.getBoundingClientRect().left;
    let best = 0;
    x.forEach((v, i) => { if (Math.abs(sx(v) - at) < Math.abs(sx(x[best]) - at)) best = i; });
    setHover(best);
  };
  const h = hover !== null && hover < x.length ? hover : null;
  const drawable = x.length > 1 && all.length > 0;
  return (
    <figure className="chart" ref={ref}>
      <figcaption>
        <span id={id}>{title} <small>{unit}</small></span>
        {series.length > 1 && (
          <span className="legend">
            {series.map((s) => <i key={s.key}><b style={{ background: s.color }} />{s.label}</i>)}
          </span>
        )}
        {note}
      </figcaption>
      {!drawable ? <p className="empty" style={{ height }}>{empty ?? "Waiting for data"}</p> : w > 0 && (
        <div className="plot">
          <svg width={w} height={height} role="img" aria-labelledby={id} tabIndex={0}
            onPointerMove={(e) => move(e.clientX, e.currentTarget)}
            onPointerLeave={() => setHover(null)} onBlur={() => setHover(null)}
            onKeyDown={(e) => {
              const d = e.key === "ArrowLeft" ? -1 : e.key === "ArrowRight" ? 1 : 0;
              if (!d) return;
              e.preventDefault();
              setHover((k) => Math.min(x.length - 1, Math.max(0, (k ?? x.length - 1) + d)));
            }}>
            {ticks(lo, hi, height < 130 ? 2 : 4).map((t) => (
              <g key={t}><line className="grid" x1={pad.l} x2={w - pad.r} y1={sy(t)} y2={sy(t)} />
                <text x={pad.l - 7} y={sy(t) + 4} textAnchor="end">{short(t)}</text></g>
            ))}
            {evenTicks(x0, x1, Math.max(2, Math.floor(w / 90)), xSteps).map((t) => (
              <text key={t} x={sx(t)} y={height - 6} textAnchor={sx(t) > w - 34 ? "end" : "middle"}>{xTick(t)}</text>
            ))}
            {band && (
              <path fill={series[0].color} opacity={0.17}
                d={`M${x.map((v, i) => `${sx(v).toFixed(1)} ${sy(band.high[i]).toFixed(1)}`).join("L")}L${
                  x.map((v, i) => `${sx(v).toFixed(1)} ${sy(band.low[i]).toFixed(1)}`).reverse().join("L")}Z`} />
            )}
            {threshold && threshold.value <= hi && (
              <g><line className="threshold" x1={pad.l} x2={w - pad.r} y1={sy(threshold.value)} y2={sy(threshold.value)} />
                <text className="threshold-label" x={pad.l + 5} y={sy(threshold.value) - 5}>{threshold.label}</text></g>
            )}
            {series.map((s) => (
              <path key={s.key} d={path(s.values)} fill="none" stroke={s.color} strokeWidth={2}
                strokeLinejoin="round" strokeLinecap="round" />
            ))}
            {h !== null && (
              <g><line className="cross" x1={sx(x[h])} x2={sx(x[h])} y1={pad.t} y2={height - pad.b} />
                {series.map((s) => s.values[h] !== null && s.values[h] !== undefined && (
                  <circle key={s.key} cx={sx(x[h])} cy={sy(s.values[h]!)} r={4.5} fill={s.color} stroke="#fff" strokeWidth={2} />
                ))}</g>
            )}
          </svg>
          {h !== null && (
            <div className="tip" style={{ left: Math.min(Math.max(sx(x[h]), 80), w - 80) }}>
              <small>{xLabel(x[h])}</small>
              {series.map((s) => s.values[h] !== null && s.values[h] !== undefined && (
                <div key={s.key}><b style={{ background: s.color }} />{series.length > 1 && `${s.label} `}
                  <strong>{short(s.values[h]!)}</strong> {unit}</div>
              ))}
              {band && <div>{band.label} <strong>{short(band.low[h])} to {short(band.high[h])}</strong></div>}
            </div>
          )}
        </div>
      )}
    </figure>
  );
}
