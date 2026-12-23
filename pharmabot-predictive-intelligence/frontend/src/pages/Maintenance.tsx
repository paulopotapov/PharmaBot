import { useMemo, useState } from "react";
import { LineChart } from "../charts/LineChart";
import { useApp } from "../context";
import type { Component, ComponentState } from "../data/types";
import { ago, percent, usePoll } from "../lib";
import { Panel, RangePicker, Status, levelMark, levelText } from "../ui";

interface Row { robot: string; c: Component; s: ComponentState }

export function Maintenance() {
  const { fleet, spec, source, robot, component, open } = useApp();
  const [days, setDays] = useState(14);
  const rows = useMemo<Row[]>(() => fleet.robots.flatMap((r) =>
    spec.components.filter((c) => r.components[c.key]).map((c) => ({ robot: r.id, c, s: r.components[c.key] })))
    .sort((a, b) => a.s.rul_h - b.s.rul_h), [fleet, spec]);
  const key = component ?? rows.find((r) => r.robot === robot)?.c.key ?? "battery";
  const label = spec.components.find((c) => c.key === key)!.label;
  const step = spec.step_seconds;
  const minutes = Math.ceil((days * 24 * step) / 60);
  const history = usePoll(() => source.predictions(robot, key, minutes), Math.max(4000, step * 1000), [robot, key, days]);
  const events = usePoll(() => source.events(), 5000, []);
  const x = (times: { time: string }[]) => {
    const end = new Date(times.at(-1)?.time ?? 0).getTime();
    return times.map((t) => (new Date(t.time).getTime() - end) / 1000 / step);
  };
  const p = history.data?.predictions ?? [];
  const t = history.data?.truth ?? [];
  const visits = fleet.robots.map((r) => ({
    robot: r.id, due: rows.filter((x) => x.robot === r.id && x.s.level),
  })).filter((v) => v.due.length).sort((a, b) => a.due[0].s.rul_low_h - b.due[0].s.rul_low_h);
  return (
    <div className="page">
      <h1>Predictive maintenance</h1>
      <div className="grid maintenance">
        <div className="stack-col">
        <Panel title="Soonest expected failures">
          <table className="ranking">
            <thead><tr><th scope="col">Component</th><th scope="col">Life left, 80% range <small>0 to 30 days</small></th><th scope="col">Risk in 7 days</th></tr></thead>
            <tbody>
              {rows.slice(0, 14).map((r) => (
                <tr key={r.robot + r.c.key} aria-selected={r.robot === robot && r.c.key === key}
                  onClick={() => open("maintenance", r.robot, r.c.key)}>
                  <th scope="row"><button className="link" onClick={(e) => { e.stopPropagation(); open("maintenance", r.robot, r.c.key); }}>{r.robot}</button> {r.c.label}</th>
                  <td>
                    <div className={`range ${r.s.level ?? "good"}`}>
                      <i style={{ left: `${r.s.rul_low_h / 7.2}%`, width: `${Math.max(1, (r.s.rul_high_h - r.s.rul_low_h) / 7.2)}%` }} />
                      <b style={{ left: `${r.s.rul_h / 7.2}%` }} />
                    </div>
                  </td>
                  <td className="num"><Status mark={levelMark(r.s.level)}>{percent(r.s.risk)}</Status></td>
                </tr>
              ))}
            </tbody>
          </table>
        </Panel>
          <Panel title="Suggested service visits">
            {visits.length === 0 && <p className="empty">No visit needed yet.</p>}
            <ul className="visits">
              {visits.map((v) => (
                <li key={v.robot}>
                  <Status mark={levelMark(v.due.some((d) => d.s.level === "critical") ? "critical" : "warning")}>{v.robot}</Status>
                  <span>within {Math.max(1, Math.round(v.due[0].s.rul_low_h / 24))} {Math.round(v.due[0].s.rul_low_h / 24) > 1 ? "days" : "day"}</span>
                  <p>{v.due.map((d, i) => (i ? d.c.service_action.replace(/^R/, "r") : d.c.service_action)).join(", ")}</p>
                </li>
              ))}
            </ul>
          </Panel>
        </div>
        <div className="stack-col">
          <Panel title={`${robot}, ${label.toLowerCase()}`} aside={<RangePicker days={days} onChange={setDays} />}>
            {history.error && <p className="error">{history.error}</p>}
            <LineChart title="Predicted life left" unit="h" x={x(p)} height={210} domain={[0, 720]}
              band={{ low: p.map((v) => v.low_h), high: p.map((v) => v.high_h), label: "80% range" }}
              series={[{ key: "rul", label: "Prediction", color: "var(--s1)", values: p.map((v) => v.rul_h) }]}
              empty="No predictions in this range" />
            <LineChart title="Actual wear in the simulator" unit="%" x={x(t)} height={130} domain={[0, 100]}
              series={[{ key: "damage", label: "Wear", color: "var(--s2)", values: t.map((v) => v.damage * 100) }]}
              note={<small className="hint">Hidden from the models, shown to check them. A part fails at 100%.</small>} />
          </Panel>
      <Panel title="Service log">
        {events.data?.length === 0 && <p className="empty">No failures or replacements recorded yet.</p>}
        <table className="log">
          <tbody>
            {events.data?.slice(0, 12).map((e) => (
              <tr key={e.id}>
                <td><Status mark={e.kind === "failed" ? "critical" : "good"}>{e.kind === "failed" ? "Failed" : "Replaced in time"}</Status></td>
                <th scope="row">{e.robot_id}</th>
                <td>{spec.components.find((c) => c.key === e.component)?.label}</td>
                <td className="num">after {Math.round(e.age_h)} h</td>
                <td className="num">{ago(e.time)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="hint">{levelText("critical")}: risk of at least 50% within 7 days. {levelText("warning")}: risk of at least 15%, or under 14 days of life left.</p>
      </Panel>
        </div>
      </div>
    </div>
  );
}
