import { useCallback, useEffect, useRef, useState } from "react";
import type { Level, Robot } from "./data/types";

export const RUL_CAP = 720;

/** Same limits as pharmabot_features/outputs.py. */
export const levelOf = (rul: number, risk: number): Level =>
  risk >= 0.5 ? "critical" : risk >= 0.15 || rul < 336 ? "warning" : null;

/** Chance that at least one part of the robot fails within seven days, if parts fail independently. */
export const robotRisk = (r: Pick<Robot, "components">) =>
  1 - Object.values(r.components).reduce((ok, c) => ok * (1 - c.risk), 1);

export interface ImpactInput {
  robots: number; downtimeCost: number; failureChance: number; failureHours: number;
  avoided: number; plannedHours: number;
}
/** Expected failures of a fleet in one period, with and without acting on the predictions. */
export function impact(i: ImpactInput) {
  const failures = i.robots * i.failureChance;
  const hours = failures * i.failureHours;
  const prevented = failures * i.avoided;
  const hoursAfter = (failures - prevented) * i.failureHours + prevented * i.plannedHours;
  return {
    failures, hours, cost: hours * i.downtimeCost,
    failuresAfter: failures - prevented, hoursAfter, costAfter: hoursAfter * i.downtimeCost,
  };
}

export function worstLevel(r: Robot): Level {
  const levels = Object.values(r.components).map((c) => c.level);
  return levels.includes("critical") ? "critical" : levels.includes("warning") ? "warning" : null;
}

/** Operating hours in words; the models stop counting at 30 days. */
export function hours(h: number): string {
  if (h >= RUL_CAP * 0.97) return "30+ days left";
  return h >= 72 ? `${Math.round(h / 24)} days left` : `${Math.round(h)} h left`;
}
/** A component name inside a sentence: "left drive motor", but still "LiDAR spindle". */
export const inText = (label: string) => (/^[A-Z][a-z]/.test(label) && !label.startsWith("LiDAR") ? label[0].toLowerCase() + label.slice(1) : label);
export const percent = (v: number | null | undefined, digits = 0) => v == null ? "–" : `${(100 * v).toFixed(digits)}%`;
export const euros = (v: number) =>
  Intl.NumberFormat("en", { style: "currency", currency: "EUR", maximumFractionDigits: 0 }).format(v);
export const compact = (n: number) =>
  Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 }).format(n);
export const bytes = (n: number) =>
  n > 1e9 ? `${(n / 1e9).toFixed(1)} GB` : `${(n / 1e6).toFixed(n > 1e8 ? 0 : 1)} MB`;
export function ago(t: string): string {
  const s = Math.max(0, (Date.now() - new Date(t).getTime()) / 1000);
  return s < 60 ? "just now" : s < 3600 ? `${Math.round(s / 60)} min ago` : `${Math.round(s / 3600)} h ago`;
}

export interface Loaded<T> { data: T | null; error: string | null; reload: () => void }

/** Fetch now and every `ms`; keeps the last good answer while a refresh fails. */
export function usePoll<T>(load: () => Promise<T>, ms: number, deps: unknown[]): Loaded<T> {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const run = useRef(0);
  const fn = useRef(load);
  fn.current = load;
  const reload = useCallback(() => {
    const id = ++run.current;
    fn.current().then(
      (d) => { if (id === run.current) { setData(d); setError(null); } },
      (e: Error) => { if (id === run.current) setError(e.message); },
    );
  }, []);
  useEffect(() => {
    setData(null);
    reload();
    const timer = setInterval(() => { if (!document.hidden) reload(); }, ms);
    return () => { run.current++; clearInterval(timer); };
  }, [ms, reload, ...deps]);
  return { data, error, reload };
}
