import { type FormEvent } from "react";
import { LineChart, type Series } from "../charts/LineChart";
import { useApp } from "../context";
import type { Infrastructure as Data } from "../data/types";
import { ago, bytes, compact, usePoll } from "../lib";
import { Panel, Status } from "../ui";

const SERVICES = [
  { key: "ingest", label: "Ingestion", unit: "messages/s", color: "var(--s1)" },
  { key: "inference", label: "Inference", unit: "predictions/s", color: "var(--s2)" },
  { key: "api", label: "API", unit: "requests/s", color: "var(--s3)" },
  { key: "trainer", label: "Training", unit: "jobs/s", color: "var(--s4)" },
];

function seriesOf(data: Data, field: "replicas" | "rate" | "lag", keys: string[]) {
  const times = [...new Set(data.history.map((h) => h.time))].sort();
  const end = new Date(times.at(-1) ?? 0).getTime();
  const x = times.map((t) => (new Date(t).getTime() - end) / 1000);
  const series: Series[] = SERVICES.filter((s) => keys.includes(s.key)).map((s) => {
    const by = new Map(data.history.filter((h) => h.service === s.key).map((h) => [h.time, h[field]]));
    return { key: s.key, label: s.label, color: s.color, values: times.map((t) => by.get(t) ?? null) };
  });
  // the newest bucket is still filling up
  return { x: x.slice(0, -1), series: series.map((s) => ({ ...s, values: s.values.slice(0, -1) })) };
}
const seconds = {
  xSteps: [60, 120, 300, 600],
  xTick: (v: number) => (v === 0 ? "now" : `${Math.round(v / 60)} min`),
  xLabel: (v: number) => (v === 0 ? "now" : `${Math.round(-v)} s ago`),
};

export function Infrastructure() {
  const { source, fleet, act } = useApp();
  const { data, error } = usePoll(() => source.infrastructure(), 3000, []);
  if (!data) return <p className="boot">{error ?? "Loading"}</p>;
  const group = (key: string) => data.replicas.filter((r) => r.service === key);
  const sum = (key: string, f: "rate" | "cpu_pct") => group(key).reduce((s, r) => s + r[f], 0);
  const load = data.database.load_robots;
  const node = (key: string) => {
    const s = SERVICES.find((v) => v.key === key)!;
    const n = group(key).length;
    return (
      <li key={key} className={n ? "" : "down"}>
        <b>{s.label}</b>
        <span className="pods" aria-label={`${n} running`}>{Array.from({ length: n }, (_, i) => <i key={i} />)}</span>
        <small>{n ? `${n} running` : "Not reporting"}</small>
        {key !== "trainer" && n > 0 && <small>{compact(sum(key, "rate"))} {s.unit}</small>}
      </li>
    );
  };
  const rate = seriesOf(data, "rate", ["ingest", "inference"]);
  const pods = seriesOf(data, "replicas", ["ingest", "inference", "api"]);
  const lag = seriesOf(data, "lag", ["inference"]);
  const submit = (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const robots = Number(new FormData(e.currentTarget).get("robots"));
    act(() => source.loadTest(robots, 180), `${robots} virtual robots are now sending data for 3 minutes`);
  };
  return (
    <div className="page">
      <h1>Infrastructure</h1>
      <Panel title="Data path">
        <ol className="flow">
          <li><b>Robots</b><small>{fleet.robots.length} simulated</small>{load > 0 && <small>{load} in the load test</small>}</li>
          <li className={data.broker_connected ? "" : "down"}><b>MQTT broker</b><small>{data.broker_connected ? "Connected" : "Unreachable"}</small></li>
          {node("ingest")}
          <li><b>TimescaleDB</b><small>{compact(data.database.telemetry_rows)} samples</small><small>{bytes(data.database.database_bytes)}, {data.database.compressed_chunks} of {data.database.chunks} chunks compressed</small></li>
          {node("inference")}
          {node("api")}
        </ol>
        <ol className="flow side">{node("trainer")}<li><b>MLflow</b><small>Experiments and model versions</small></li></ol>
      </Panel>
      <div className="grid halves">
        <Panel title="Autoscaling">
          {data.autoscalers === null ? (
            <p className="empty">Not running in Kubernetes, so replica counts are fixed. Start the cluster with <code>make k8s-up</code> to see autoscaling.</p>
          ) : (
            <table className="scalers">
              <thead><tr><th scope="col">Service</th><th scope="col">Replicas</th><th scope="col">CPU, target</th></tr></thead>
              <tbody>
                {data.autoscalers.map((a) => (
                  <tr key={a.service}>
                    <th scope="row">{SERVICES.find((s) => s.key === a.service)?.label ?? a.service}</th>
                    <td><span className="slots">{Array.from({ length: a.max }, (_, i) => <i key={i} className={i < a.current ? "on" : i < a.desired ? "coming" : ""} />)}</span> {a.current} of {a.max}</td>
                    <td className="num">{a.cpu_pct === null ? "–" : `${a.cpu_pct}%`}, {a.cpu_target_pct}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          {source.live && (
            <form className="train" onSubmit={submit}>
              <label className="field">Virtual robots<input name="robots" type="number" min={10} max={2000} defaultValue={400} required /></label>
              <button type="submit" disabled={load > 0}>{load > 0 ? "Load test running" : "Run load test"}</button>
            </form>
          )}
          <p className="hint">The load test sends one extra sample per second for every virtual robot, for 3 minutes.</p>
        </Panel>
        <Panel title="Running instances">
          <div className="scroll"><table className="log">
            <thead><tr><th scope="col">Service</th><th scope="col">Instance</th><th scope="col">CPU</th><th scope="col">Memory</th></tr></thead>
            <tbody>
              {data.replicas.map((r) => (
                <tr key={r.instance + r.service}>
                  <th scope="row"><Status mark="good">{SERVICES.find((s) => s.key === r.service)?.label ?? r.service}</Status></th>
                  <td><code>{r.instance}</code></td><td className="num">{r.cpu_pct.toFixed(0)}%</td><td className="num">{r.memory_mb.toFixed(0)} MB</td>
                </tr>
              ))}
            </tbody>
          </table></div>
        </Panel>
      </div>
      <Panel title="Last 15 minutes">
        <div className="charts thirds">
          <LineChart title="Throughput" unit="per second" {...rate} {...seconds} domain={[0, null]} />
          <LineChart title="Replicas" unit="" {...pods} {...seconds} step domain={[0, null]} />
          <LineChart title="Prediction delay" unit="s" {...lag} {...seconds} domain={[0, null]} />
        </div>
      </Panel>
      <Audit />
    </div>
  );
}

/** Who changed what. The log names no people, so it is only shown to a signed-in operator. */
function Audit() {
  const { source } = useApp();
  const signedIn = source.signedIn();
  const { data, error } = usePoll(() => (signedIn ? source.audit() : Promise.resolve([])), 5000, [signedIn]);
  if (!source.live) return null;
  return (
    <Panel title="Operator actions">
      {!signedIn && <p className="empty">Shown after signing in as operator. The first action you take asks for the password.</p>}
      {error && <p className="error">{error}</p>}
      {signedIn && data?.length === 0 && <p className="empty">No actions yet.</p>}
      <div className="scroll"><table className="log">
        <tbody>
          {data?.slice(0, 20).map((a) => (
            <tr key={a.id}>
              <th scope="row">{a.action[0].toUpperCase() + a.action.slice(1)}</th><td>{a.target ?? "–"}</td>
              <td>{Object.entries(a.detail).map(([k, v]) => `${k.replaceAll("_", " ")}: ${v}`).join(", ")}</td>
              <td className="num">{ago(a.time)}</td>
            </tr>
          ))}
        </tbody>
      </table></div>
    </Panel>
  );
}
