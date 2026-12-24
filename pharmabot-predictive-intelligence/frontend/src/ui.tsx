import type { ReactNode } from "react";
import { Select } from "./Select";
import type { Level, Robot } from "./data/types";
import { worstLevel } from "./lib";

const ICON = {
  critical: <path d="M8 1.5 15 14H1zM8 6v3.6M8 11.8v.2" />,
  warning: <path d="M8 1.6a6.4 6.4 0 1 1 0 12.8A6.4 6.4 0 0 1 8 1.6zM8 4.6v3.8M8 11v.2" />,
  good: <path d="m3 8.4 3.3 3.3L13 5" />,
  repair: <path d="M4 8h8" />,
};
export type Mark = keyof typeof ICON;

export function Status({ mark, children }: { mark: Mark; children: ReactNode }) {
  return (
    <span className={`status ${mark}`}>
      <svg viewBox="0 0 16 16" aria-hidden="true">{ICON[mark]}</svg>{children}
    </span>
  );
}
export const levelMark = (l: Level | undefined, inService = true): Mark => (!inService ? "repair" : (l ?? "good"));
export const levelText = (l: Level | undefined, inService = true) =>
  !inService ? "In repair" : l === "critical" ? "Service now" : l === "warning" ? "Service soon" : "Healthy";

export function Panel({ title, aside, children, className = "" }: {
  title: ReactNode; aside?: ReactNode; children: ReactNode; className?: string;
}) {
  return (
    <section className={`panel ${className}`}>
      <header><h2>{title}</h2>{aside}</header>
      {children}
    </section>
  );
}

export function RobotPicker({ robots, value, onChange, label = "Robot" }: {
  robots: Robot[]; value: string; onChange: (id: string) => void; label?: string;
}) {
  return (
    <Select inline label={label} value={value} onChange={onChange}
      options={robots.map((r) => ({ value: r.id, label: r.id, mark: levelMark(worstLevel(r), r.in_service) }))} />
  );
}

export function Tabs<T extends string>({ label, tabs, value, onChange }: {
  label: string; tabs: Record<T, string>; value: T; onChange: (t: T) => void;
}) {
  return (
    <div className="segmented tabs" role="group" aria-label={label}>
      {(Object.keys(tabs) as T[]).map((t) => (
        <button key={t} aria-pressed={t === value} onClick={() => onChange(t)}>{tabs[t]}</button>
      ))}
    </div>
  );
}

/** One headline number with the words that make it meaningful. */
export function Figure({ value, label, note, mark }: { value: ReactNode; label: string; note?: ReactNode; mark?: Mark }) {
  return (
    <div className="kpi">
      <span>{mark && <i className={`dot ${mark}`} />}{label}</span>
      <strong>{value}</strong>
      {note && <small>{note}</small>}
    </div>
  );
}

/** Horizontal bars for comparing a few named numbers. */
export function Bars({ rows, format, color = "var(--s1)" }: {
  rows: { key: string; label: ReactNode; value: number; mark?: boolean }[]; format: (v: number) => string; color?: string;
}) {
  const top = Math.max(...rows.map((r) => r.value), 1e-9);
  return (
    <ul className="bars">
      {rows.map((r) => (
        <li key={r.key}><span>{r.label}</span>
          <div className="bar"><i style={{ width: `${(82 * Math.max(r.value, 0)) / top}%`, background: r.mark === false ? undefined : color }} /><span>{format(r.value)}</span></div></li>
      ))}
    </ul>
  );
}

export function RangePicker({ days, onChange, options = [3, 7, 14] }: {
  days: number; onChange: (d: number) => void; options?: number[];
}) {
  return (
    <div className="segmented" role="group" aria-label="Time range in operating days">
      {options.map((d) => (
        <button key={d} aria-pressed={d === days} onClick={() => onChange(d)}>{d} days</button>
      ))}
    </div>
  );
}
