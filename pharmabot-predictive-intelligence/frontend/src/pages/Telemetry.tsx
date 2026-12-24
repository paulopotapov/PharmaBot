import { useState } from "react";
import { Select } from "../Select";
import { LineChart, type Series, short } from "../charts/LineChart";
import { useApp } from "../context";
import type { Channel, Telemetry as Data } from "../data/types";
import { percent, usePoll } from "../lib";
import { Panel, RangePicker, RobotPicker, Status, Tabs } from "../ui";

const GROUPS = [
  { key: "motors", title: "Motors and wheels" }, { key: "battery", title: "Battery" },
  { key: "electronics", title: "LiDAR, cooling, controller and computer" }, { key: "operation", title: "Operation" },
];
const VIEWS = { signals: "Signals", analysis: "Analysis", quality: "Data quality" };

/** Hours relative to the newest sample of the main robot. */
const axis = (d: Data | null) => d?.hour.map((h) => h - (d.hour.at(-1) ?? 0)) ?? [];
/** The other robot's values at the same relative hours; robots have different hour counters. */
function align(x: number[], other: Data | null, key: string): (number | null)[] {
  if (!other) return [];
  const at = new Map(axis(other).map((h, i) => [h, other.channels[key]?.[i] ?? null]));
  return x.map((h) => at.get(h) ?? null);
}

export function Telemetry() {
  const { fleet, spec, source, robot, open } = useApp();
  const [view, setView] = useState<keyof typeof VIEWS>("signals");
  const [days, setDays] = useState(7);
  const [versus, setVersus] = useState("");
  const minutes = Math.ceil((days * 24 * spec.step_seconds) / 60);
  const pace = Math.max(2000, spec.step_seconds * 1000);
  const { data, error } = usePoll(() => source.telemetry(robot, minutes), pace, [robot, days]);
  const other = usePoll(() => versus ? source.telemetry(versus, minutes) : Promise.resolve(null), pace, [versus, days]);
  const x = axis(data);
  const csv = source.csvUrl(robot, minutes);
  const series = (c: Channel): Series[] => [
    { key: robot, label: robot, color: "var(--s1)", values: data?.channels[c.key] ?? [] },
    ...(versus && other.data ? [{ key: versus, label: versus, color: "var(--s2)", values: align(x, other.data, c.key) }] : []),
  ];
  return (
    <div className="page">
      <div className="toolbar"><h1>Telemetry</h1><Tabs label="Telemetry views" tabs={VIEWS} value={view} onChange={setView} /></div>
      {view !== "quality" && (
        <div className="toolbar">
          <RobotPicker robots={fleet.robots} value={robot} onChange={(r) => { if (r === versus) setVersus(""); open("telemetry", r); }} />
          {view === "signals" && (
            <Select inline label="Compare with" value={versus} onChange={setVersus}
              options={[{ value: "", label: "No robot" }, ...fleet.robots.filter((r) => r.id !== robot).map((r) => ({ value: r.id, label: r.id }))]} />
          )}
          <RangePicker days={days} onChange={setDays} />
          {csv && <a className="button quiet" href={csv} download>Download CSV</a>}
        </div>
      )}
      {error && <p className="error">{error}</p>}
      {view === "signals" && <>
        <Anomaly data={data} />
        {GROUPS.map((g) => (
          <Panel key={g.key} title={g.title}>
            <div className="charts">
              {spec.channels.filter((c) => c.group === g.key).map((c) => (
                <LineChart key={c.key} title={c.label} unit={c.unit} x={x} series={series(c)} />
              ))}
            </div>
          </Panel>
        ))}
      </>}
      {view === "analysis" && <Analysis data={data} x={x} />}
      {view === "quality" && <QualityView />}
      <p className="hint">One sample summarises one operating hour. The simulator produces one every {spec.step_seconds === 1 ? "second" : `${spec.step_seconds} seconds`}.</p>
    </div>
  );
}

function Anomaly({ data }: { data: Data | null }) {
  const { spec } = useApp();
  const end = new Date(data?.time.at(-1) ?? 0).getTime();
  const ax = data?.anomaly.time.map((t) => (new Date(t).getTime() - end) / 1000 / spec.step_seconds) ?? [];
  // the score pauses after a repair, but the axis still ends now, like the charts below
  const scored = ax.length > 0;
  return (
    <Panel title="Anomaly score">
      <LineChart title="How unusual the last hours look compared with the robot's own recent baseline" unit="" height={150}
        x={scored ? [...ax, 0] : ax} domain={[0, null]} threshold={{ value: 1, label: "Alarm" }}
        series={[{ key: "score", label: "Score", color: "var(--s1)", values: scored ? [...data!.anomaly.score, null] : [] }]}
        empty="Paused: the score restarts 48 operating hours after a repair" />
    </Panel>
  );
}

interface Stats { c: Channel; mean: number; spread: number; low: number; high: number; perDay: number; steady: number }

/** Least-squares slope per day, and how much of the variation that line explains. */
export function describe(x: number[], values: (number | null)[]) {
  const p = values.map((v, i) => [x[i], v] as const).filter((q): q is readonly [number, number] => q[1] !== null);
  if (p.length < 24) return null;
  const n = p.length;
  const mx = p.reduce((s, [a]) => s + a, 0) / n;
  const my = p.reduce((s, [, b]) => s + b, 0) / n;
  let sxx = 0, sxy = 0, syy = 0;
  for (const [a, b] of p) { sxx += (a - mx) ** 2; sxy += (a - mx) * (b - my); syy += (b - my) ** 2; }
  const v = p.map(([, b]) => b);
  return {
    mean: my, spread: Math.sqrt(syy / n), low: Math.min(...v), high: Math.max(...v),
    perDay: (24 * sxy) / (sxx || 1), steady: syy > 0 && sxx > 0 ? sxy ** 2 / (sxx * syy) : 0,
  };
}

/** Pearson correlation over the hours where both are known. */
export function correlation(a: (number | null)[], b: (number | null)[]): number | null {
  const p = a.map((v, i) => [v, b[i]]).filter((q): q is [number, number] => q[0] !== null && q[1] != null);
  if (p.length < 24) return null;
  const n = p.length;
  const ma = p.reduce((s, q) => s + q[0], 0) / n;
  const mb = p.reduce((s, q) => s + q[1], 0) / n;
  let ab = 0, aa = 0, bb = 0;
  for (const [u, v] of p) { ab += (u - ma) * (v - mb); aa += (u - ma) ** 2; bb += (v - mb) ** 2; }
  return aa && bb ? ab / Math.sqrt(aa * bb) : null;
}

function Analysis({ data, x }: { data: Data | null; x: number[] }) {
  const { spec } = useApp();
  const [key, setKey] = useState("motor_left_vib_mms");
  if (!data) return <p className="empty">Loading</p>;
  const rows = spec.channels.flatMap((c): Stats[] => {
    const s = describe(x, data.channels[c.key]);
    return s ? [{ c, ...s }] : [];
  }).sort((a, b) => b.steady - a.steady);
  const chosen = spec.channels.find((c) => c.key === key)!;
  const related = spec.channels.filter((c) => c.key !== key)
    .map((c) => ({ c, r: correlation(data.channels[key], data.channels[c.key]) }))
    .filter((v) => v.r !== null).sort((a, b) => Math.abs(b.r!) - Math.abs(a.r!)).slice(0, 8);
  return (
    <div className="grid maintenance">
      <Panel title="Which signals are drifting?">
        <div className="scroll"><table className="ranking signals">
          <thead><tr><th scope="col">Signal</th><th scope="col">Mean</th><th scope="col">Spread</th><th scope="col">Change per day</th><th scope="col">Explained by the trend</th></tr></thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.c.key} aria-selected={r.c.key === key} onClick={() => setKey(r.c.key)}>
                <th scope="row"><button className="link" onClick={() => setKey(r.c.key)}>{r.c.label}</button> <small>{r.c.unit}</small></th>
                <td className="num">{short(r.mean)}</td><td className="num">{short(r.spread)}</td>
                <td className="num">{r.perDay > 0 && "+"}{short(r.perDay)}</td><td className="num">{percent(r.steady)}</td>
              </tr>
            ))}
          </tbody>
        </table></div>
        <p className="hint">A high share means the signal moved steadily in one direction, which is what wear does. The daily rhythm of work lowers it.</p>
      </Panel>
      <div className="stack-col">
        <Panel title={chosen.label}>
          <LineChart title="Hourly values" unit={chosen.unit} x={x} height={220}
            series={[{ key, label: chosen.label, color: "var(--s1)", values: data.channels[key] }]} />
        </Panel>
        <Panel title="Moves together with">
          <ul className="bars">
            {related.map(({ c, r }) => (
              <li key={c.key}><span>{c.label}</span>
                <div className="bar"><i style={{ width: `${70 * Math.abs(r!)}%`, background: r! > 0 ? "var(--s1)" : "var(--s2)" }} /><span>{r!.toFixed(2)}</span></div></li>
            ))}
          </ul>
          <p className="hint">Correlation from −1 to 1. Signals that share the workload correlate without one causing the other.</p>
        </Panel>
      </div>
    </div>
  );
}

function QualityView() {
  const { source, spec } = useApp();
  const quality = usePoll(() => source.quality(30), 5000, []);
  const drift = usePoll(() => source.drift(), 10_000, []);
  const label = (k: string) => spec.channels.find((c) => c.key === k)?.label ?? k;
  const worst = (m: Record<string, number>, n: number) => {
    const [k, v] = Object.entries(m).sort((a, b) => b[1] - a[1])[0] ?? ["", 0];
    return v / n > 0.02 ? `${label(k)}, ${percent(v / n)} missing` : "None stands out";
  };
  return (
    <div className="grid maintenance">
      <Panel title="Readings received in the last 30 minutes">
        <div className="scroll"><table className="log">
          <thead><tr><th scope="col">Robot</th><th scope="col">Hours received</th><th scope="col">Readings missing</th><th scope="col">Impossible values</th><th scope="col">Weakest sensor</th></tr></thead>
          <tbody>
            {quality.data?.map((q) => (
              <tr key={q.robot_id}>
                <th scope="row"><Status mark={q.missing_share > 0.05 ? "warning" : "good"}>{q.robot_id}</Status></th>
                <td className="num">{q.samples} of {q.hours}</td><td className="num">{percent(q.missing_share, 1)}</td>
                <td className="num">{q.impossible}</td><td>{worst(q.missing, q.samples)}</td>
              </tr>
            ))}
          </tbody>
        </table></div>
        <p className="hint">Values outside a sensor's physical range are stored as missing. Short gaps are bridged with the last good value for at most 12 hours, and the models know how much was missing.</p>
      </Panel>
      <Panel title="Drift from the training data">
        {drift.data?.length === 0 && <p className="empty">The first check runs once the fleet has sent 500 samples.</p>}
        <div className="scroll"><table className="log">
          <tbody>
            {drift.data?.slice(0, 14).map((d) => (
              <tr key={d.channel}>
                <th scope="row"><Status mark={d.psi > d.psi_limit ? "warning" : "good"}>{label(d.channel)}</Status></th>
                <td className="num">{d.psi.toFixed(2)}</td><td className="num"><small>limit {d.psi_limit.toFixed(2)}</small></td>
              </tr>
            ))}
          </tbody>
        </table></div>
        <p className="hint">Population stability index against the training fleet. The limit is what one in a hundred healthy fleets of eight robots reaches by chance.</p>
      </Panel>
    </div>
  );
}
