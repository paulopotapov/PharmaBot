import { useCallback, useEffect, useRef, useState } from "react";
import type { Level, Robot } from "./data/types";

export const RUL_CAP = 720;

export function worstLevel(r: Robot): Level {
  const levels = Object.values(r.components).map((c) => c.level);
  return levels.includes("critical") ? "critical" : levels.includes("warning") ? "warning" : null;
}

/** Operating hours in words; the models stop counting at 30 days. */
export function hours(h: number): string {
  if (h >= RUL_CAP * 0.97) return "30+ days left";
  return h >= 72 ? `${Math.round(h / 24)} days left` : `${Math.round(h)} h left`;
}
export const percent = (v: number | null, digits = 0) => v === null ? "–" : `${(100 * v).toFixed(digits)}%`;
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
