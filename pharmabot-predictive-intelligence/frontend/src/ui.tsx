import type { ReactNode } from "react";
import type { Level } from "./data/types";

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

export function RobotPicker({ robots, value, onChange }: {
  robots: { id: string }[]; value: string; onChange: (id: string) => void;
}) {
  return (
    <label className="field inline">Robot
      <select value={value} onChange={(e) => onChange(e.target.value)}>
        {robots.map((r) => <option key={r.id}>{r.id}</option>)}
      </select>
    </label>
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
