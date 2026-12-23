import { type FormEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { type App as AppState, AppContext } from "./context";
import { ApiError } from "./data/http";
import type { DataSource, Fleet, Spec } from "./data/types";
import { Infrastructure } from "./pages/Infrastructure";
import { Maintenance } from "./pages/Maintenance";
import { Models } from "./pages/Models";
import { Overview } from "./pages/Overview";
import { Telemetry } from "./pages/Telemetry";
import { Twin } from "./pages/Twin";

const PAGES = [
  { id: "overview", label: "Overview", view: Overview, icon: "M3 11.5 12 4l9 7.5M5.5 10v9.5h13V10" },
  { id: "twin", label: "Digital Twin", view: Twin, icon: "m12 3 8 4.5v9L12 21l-8-4.5v-9zM4 7.5l8 4.5 8-4.5M12 12v9" },
  { id: "maintenance", label: "Predictive Maintenance", view: Maintenance, icon: "M14.5 6.5a4 4 0 0 1 5-1l-2.7 2.7 1.8 1.8L21 7.5a4.3 4.3 0 0 1-6 5L7.5 20 4 16.5 11.5 9a4.3 4.3 0 0 1 3-2.5z" },
  { id: "telemetry", label: "Live Telemetry", view: Telemetry, icon: "M3 13h4l2.5-7 4.5 12 2.5-7H21" },
  { id: "models", label: "AI Models", view: Models, icon: "M6 6h.01M6 12h.01M6 18h.01M12 9h.01M12 15h.01M18 12h.01M6 6l6 3 6 3-6 3-6 3M6 12l6-3M6 12l6 3" },
  { id: "infrastructure", label: "Infrastructure", view: Infrastructure, icon: "M4 5h16v5H4zM4 14h16v5H4zM7.5 7.5h.01M7.5 16.5h.01" },
];
const pageFromHash = () => PAGES.find((p) => p.id === location.hash.slice(1))?.id ?? "overview";

/** Keeps the current page visible in the sideways menu on phones. */
const reveal = (a: HTMLAnchorElement | null) => a?.scrollIntoView({ block: "nearest", inline: "center" });

export function App({ source }: { source: DataSource }) {
  const [page, setPage] = useState(pageFromHash);
  const [spec, setSpec] = useState<Spec | null>(null);
  const [fleet, setFleet] = useState<Fleet | null>(null);
  const [connected, setConnected] = useState(true);
  const [robot, setRobot] = useState("");
  const [component, setComponent] = useState<string | null>(null);
  const [notice, setNotice] = useState<{ text: string; bad: boolean } | null>(null);
  const [pending, setPending] = useState<{ run: () => Promise<void>; done: string } | null>(null);
  const main = useRef<HTMLElement>(null);

  useEffect(() => {
    let timer = 0;
    const load = () => source.spec().then(setSpec, () => { setConnected(false); timer = window.setTimeout(load, 3000); });
    load();
    return () => clearTimeout(timer);
  }, [source]);
  useEffect(() => source.watchFleet(setFleet, setConnected), [source]);
  useEffect(() => {
    const follow = () => setPage(pageFromHash());
    addEventListener("hashchange", follow);
    return () => removeEventListener("hashchange", follow);
  }, []);
  useEffect(() => { main.current?.scrollTo(0, 0); }, [page]);
  useEffect(() => {
    if (!notice) return;
    const t = setTimeout(() => setNotice(null), 6000);
    return () => clearTimeout(t);
  }, [notice]);

  const execute = useCallback(async (run: () => Promise<void>, done: string) => {
    try {
      await run();
      setNotice({ text: done, bad: false });
    } catch (e) {
      if (e instanceof ApiError && e.status === 401) setPending({ run, done });
      else setNotice({ text: (e as Error).message, bad: true });
    }
  }, []);
  const act = useCallback(async (run: () => Promise<void>, done: string) => {
    if (source.live && !source.signedIn()) setPending({ run, done });
    else await execute(run, done);
  }, [source, execute]);

  // open on the robot that needs attention most
  const first = fleet?.alerts[0]?.robot_id ?? fleet?.robots[0]?.id ?? "";
  const current = fleet?.robots.some((r) => r.id === robot) ? robot : first;
  useEffect(() => { if (!robot && first) setRobot(first); }, [robot, first]);

  const state = useMemo<AppState | null>(() => spec && fleet && {
    source, spec, fleet, connected, robot: current, component, act,
    open: (p, r, c) => {
      if (r) setRobot(r);
      if (c !== undefined) setComponent(c);
      if (p !== pageFromHash()) location.hash = p;
    },
  }, [source, spec, fleet, connected, current, component, act]);

  const View = PAGES.find((p) => p.id === page)!.view;
  const open = fleet?.alerts.filter((a) => !a.acked_at).length ?? 0;
  return (
    <div className="shell">
      <nav aria-label="Main">
        <div className="brand">
          <svg viewBox="0 0 32 32" aria-hidden="true"><path d="M3 5l8 4h10l8-4v18a5 5 0 0 1-5 5H8a5 5 0 0 1-5-5z" /><circle cx="11" cy="18" r="3" /><circle cx="21" cy="18" r="3" /></svg>
          <span>PharmaBot<small>Predictive Intelligence</small></span>
        </div>
        {PAGES.map((p) => (
          <a key={p.id} href={`#${p.id}`} ref={p.id === page ? reveal : undefined} aria-current={p.id === page ? "page" : undefined}>
            <svg viewBox="0 0 24 24" aria-hidden="true"><path d={p.icon} /></svg><span>{p.label}</span>
            {p.id === "overview" && open > 0 && <em aria-label={`${open} open alerts`}>{open}</em>}
          </a>
        ))}
        <p className="origin">
          {source.live
            ? <><i className={connected ? "on" : "off"} />{connected ? "Live from the simulator" : "Reconnecting"}</>
            : <><i className="on" />Recorded demo</>}
          <small>All robot data is simulated. Real failure predictions need validation on physical robots.</small>
        </p>
      </nav>
      <main ref={main}>
        {!connected && state && <p className="banner" role="status">Connection lost. Showing the last known state while reconnecting.</p>}
        {state && state.fleet.robots.length > 0
          ? <AppContext.Provider value={state}><View /></AppContext.Provider>
          : <p className="boot" role="status">{connected ? "Waiting for the first robot data" : "The API is not reachable yet, trying again"}</p>}
      </main>
      {notice && <p className={`notice ${notice.bad ? "bad" : ""}`} role="status">{notice.text}</p>}
      {pending && (
        <SignIn onClose={() => setPending(null)} onSubmit={async (password) => {
          await source.signIn(password);
          setPending(null);
          await execute(pending.run, pending.done);
        }} />
      )}
    </div>
  );
}

function SignIn({ onSubmit, onClose }: { onSubmit: (p: string) => Promise<void>; onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  useEffect(() => dialog.current?.showModal(), []);
  const submit = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    setBusy(true);
    try {
      await onSubmit(String(new FormData(e.currentTarget).get("password")));
    } catch (err) {
      setError((err as Error).message);
      setBusy(false);
    }
  };
  return (
    <dialog ref={dialog} onClose={onClose}>
      <form onSubmit={submit}>
        <h2>Sign in as operator</h2>
        <p>Actions that change the fleet or the models need the operator password from <code>infrastructure/.env</code>.</p>
        <label className="field">Password
          <input name="password" type="password" autoComplete="current-password" required autoFocus />
        </label>
        {error && <p className="error" role="alert">{error}</p>}
        <footer>
          <button type="button" className="quiet" onClick={onClose}>Cancel</button>
          <button type="submit" disabled={busy}>Sign in</button>
        </footer>
      </form>
    </dialog>
  );
}
