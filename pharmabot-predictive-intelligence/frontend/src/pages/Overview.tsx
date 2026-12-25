import { useState } from "react";
import { useApp } from "../context";
import { ago, hours, percent, robotRisk, usePoll, worstLevel } from "../lib";
import { FleetView } from "../twin/FleetView";
import { TwinView } from "../twin/TwinView";
import { Figure, Panel, RobotPicker, Status, Tabs, levelMark, levelText } from "../ui";

const SHOWN = 4;

export function Overview() {
  const { fleet, spec, open, act, source } = useApp();
  const orders = usePoll(() => source.workOrders(), 5000, []);
  const quality = usePoll(() => source.quality(30), 10_000, []);
  const [all, setAll] = useState(false);
  const [view, setView] = useState<"fleet" | "single">("fleet");
  const [selectedId, setSelectedId] = useState("");
  const selected = fleet.robots.find((r) => r.id === selectedId) ?? fleet.robots[0];
  const total = fleet.robots.length;
  const due = fleet.robots.filter((r) => worstLevel(r) === "critical").length;
  const soon = fleet.robots.filter((r) => worstLevel(r) === "warning").length;
  const working = fleet.robots.filter((r) => r.in_service).length;
  const healthy = total - due - soon;
  const parts = fleet.robots.flatMap((r) => spec.components.filter((c) => r.components[c.key])
    .map((c) => ({ robot: r.id, c, s: r.components[c.key] })));
  const expected = parts.reduce((n, p) => n + p.s.risk, 0);
  const next = parts.filter((p) => p.s.level).sort((a, b) => b.s.risk - a.s.risk || a.s.rul_h - b.s.rul_h).slice(0, 5);
  const waiting = orders.data?.filter((o) => o.status === "open" || o.status === "started") ?? [];
  const missing = quality.data?.length ? quality.data.reduce((n, q) => n + q.missing_share, 0) / quality.data.length : null;
  const headline = due
    ? `${due} of ${total} robots ${due === 1 ? "is" : "are"} likely to fail within 7 days`
    : soon ? `No failure expected within 7 days, ${soon} ${soon === 1 ? "robot needs" : "robots need"} service soon`
      : "The whole fleet is healthy";
  return (
    <>
      <section className="fleet-hero">
        <header className="fleet-header">
          <div><h1>Fleet overview</h1><p>{headline}</p></div>
          <div className="fleet-controls">
            <Tabs label="Robot visualization" tabs={{ fleet: "Fleet view", single: "Single robot" }} value={view} onChange={setView} />
            {view === "single" && <RobotPicker robots={fleet.robots} value={selected.id} onChange={setSelectedId} />}
          </div>
        </header>
        <div className="hero">
          {view === "fleet"
            ? <FleetView robots={fleet.robots} onOpen={(id) => { setSelectedId(id); setView("single"); }} />
            : <TwinView robot={selected} components={spec.components} selected={null} onSelect={(key) => open("twin", selected.id, key)}
                seeThrough={false} explode={0} motion={false} fanRpm={0} presentation />}
        </div>
        <footer className="fleet-footer">
          <span>{view === "fleet" ? `${total} robots · Select a unit to inspect` : "Drag to rotate · Scroll to zoom"}</span>
          {view === "single" && <button className="quiet" onClick={() => open("twin", selected.id, null)}>Open digital twin ↗</button>}
          {view === "fleet" && <span>Recorded or live simulated telemetry</span>}
        </footer>
      </section>
      <div className="page">
        <section className="kpis" aria-label="Fleet at a glance">
          <Figure label="Working now" value={`${working} of ${total}`} note={working < total ? `${total - working} in repair` : "None in repair"} mark={working < total ? "repair" : "good"} />
          <Figure label="Healthy" value={healthy} note={`${soon} service soon, ${due} service now`} mark="good" />
          <Figure label="Expected failures, 7 days" value={expected.toFixed(1)} note="Sum of all part risks, if nothing is replaced" />
          <Figure label="Open work orders" value={waiting.length} note={`${waiting.filter((o) => o.priority === 1).length} urgent`} />
          <Figure label="Readings received" value={missing === null ? "–" : percent(1 - missing, 1)} note="Last 30 minutes, all sensors" />
        </section>
        <div className="grid overview">
          <Panel title="Act on these first" aside={<button className="quiet" onClick={() => open("maintenance")}>Plan maintenance</button>}>
            {next.length === 0 && <p className="empty">No part needs service.</p>}
            <ol className="first">
              {next.map((p) => (
                <li key={p.robot + p.c.key}>
                  <Status mark={levelMark(p.s.level)}>{p.robot}</Status>
                  <div><b>{p.c.label}</b><small>{p.c.service_action}. Look at {p.c.inspect}.</small></div>
                  <span className="num"><b>{hours(p.s.rul_h)}</b><small>{percent(p.s.risk)} risk in 7 days</small></span>
                  <button className="quiet" onClick={() => open("twin", p.robot, p.c.key)}>Inspect</button>
                </li>
              ))}
            </ol>
          </Panel>
          <Panel title="Open alerts" aside={<span className="count">{fleet.alerts.length}</span>}>
            {fleet.alerts.length === 0 && <p className="empty">Nothing needs attention right now.</p>}
            <ul className="alerts">
              {fleet.alerts.slice(0, all ? undefined : SHOWN).map((a) => (
                <li key={a.id} className={a.acked_at ? "seen" : ""}>
                  <div>
                    <Status mark={a.severity}>{a.robot_id}</Status>
                    <p>{a.message}</p>
                    <small>{ago(a.opened_at)}{a.acked_at && ", acknowledged"}</small>
                  </div>
                  <span className="actions">
                    <button className="quiet" onClick={() => open("twin", a.robot_id, a.component)}>Inspect</button>
                    {!a.acked_at && source.live && (
                      <button className="quiet" onClick={() => act(() => source.acknowledge(a.id), "Alert acknowledged")}>Acknowledge</button>
                    )}
                  </span>
                </li>
              ))}
            </ul>
            {fleet.alerts.length > SHOWN && (
              <button className="quiet small" onClick={() => setAll(!all)}>{all ? "Show fewer" : `Show all ${fleet.alerts.length}`}</button>
            )}
          </Panel>
        </div>
        <Panel title="Remaining life by component">
          <div className="scroll">
            <table className="matrix">
              <thead><tr><th scope="col">Robot</th><th scope="col">Any failure in 7 days</th>{spec.components.map((c) => <th scope="col" key={c.key}>{c.label}</th>)}</tr></thead>
              <tbody>
                {fleet.robots.map((r) => (
                  <tr key={r.id}>
                    <th scope="row">
                      <button className="link" onClick={() => open("twin", r.id, null)}>{r.id}</button>
                      <Status mark={levelMark(worstLevel(r), r.in_service)}>{levelText(worstLevel(r), r.in_service)}</Status>
                    </th>
                    <td className="num">{percent(robotRisk(r))}</td>
                    {spec.components.map((c) => {
                      const s = r.components[c.key];
                      return (
                        <td key={c.key}>
                          {s ? (
                            <button className={`cell ${s.level ?? "good"}`} onClick={() => open("twin", r.id, c.key)}
                              title={`${c.label}: ${percent(s.risk)} risk of failure within 7 days`}>
                              <span>{hours(s.rul_h).replace(" left", "")}</span>
                              <i style={{ width: `${Math.max(3, (s.rul_h / 720) * 100)}%` }} />
                            </button>
                          ) : "–"}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>
      </div>
    </>
  );
}
