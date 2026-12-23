import { useState } from "react";
import { LineChart } from "../charts/LineChart";
import { useApp } from "../context";
import { hours, percent, usePoll, worstLevel } from "../lib";
import { TwinView } from "../twin/TwinView";
import { RobotPicker, Status, levelMark, levelText } from "../ui";

export function Twin() {
  const { fleet, spec, source, robot: id, component, open, act } = useApp();
  const [seeThrough, setSeeThrough] = useState(true);
  const [explode, setExplode] = useState(0);
  const robot = fleet.robots.find((r) => r.id === id)!;
  const select = (key: string | null) => open("twin", id, key);
  const minutes = Math.ceil((72 * spec.step_seconds) / 60);
  const { data } = usePoll(() => source.telemetry(id, minutes), Math.max(2000, spec.step_seconds * 1000), [id]);
  const chosen = spec.components.find((c) => c.key === component);
  const state = chosen && robot.components[chosen.key];
  const mood = worstLevel(robot);
  const x = data ? data.hour.map((h) => h - (data.hour.at(-1) ?? 0)) : [];
  return (
    <div className="twin">
      <div className="twin-stage">
        <div className="twin-bar">
          <h1>Digital twin</h1>
          <RobotPicker robots={fleet.robots} value={id} onChange={(r) => open("twin", r, component)} />
          <Status mark={levelMark(mood, robot.in_service)}>{levelText(mood, robot.in_service)}</Status>
        </div>
        <TwinView robot={robot} components={spec.components} selected={component} onSelect={select}
          seeThrough={seeThrough} explode={explode} />
        <div className="twin-tools">
          <label className="check"><input type="checkbox" checked={seeThrough} onChange={(e) => setSeeThrough(e.target.checked)} />See-through shell</label>
          <label className="slider">Exploded view
            <input type="range" min={0} max={1} step={0.01} value={explode} onChange={(e) => setExplode(Number(e.target.value))} />
          </label>
        </div>
      </div>
      <aside className="inspector" aria-live="off">
        {chosen && state ? (
          <>
            <button className="quiet back" onClick={() => select(null)}>All components</button>
            <header>
              <h2>{chosen.label}</h2>
              <Status mark={levelMark(state.level)}>{levelText(state.level)}</Status>
            </header>
            <div className="figure">
              <strong>{hours(state.rul_h).replace(" left", "")}</strong>
              <span>estimated life left, 80% range {Math.round(state.rul_low_h)} to {Math.round(state.rul_high_h)} operating hours</span>
            </div>
            <dl>
              <div><dt>Risk of failure within 7 days</dt><dd>{percent(state.risk)}</dd></div>
              <div><dt>Hours since installed</dt><dd>{Math.round(state.age_h)}</dd></div>
              <div><dt>Typical life</dt><dd>{chosen.mean_life_h} h</dd></div>
            </dl>
            {chosen.channels.map((k) => {
              const ch = spec.channels.find((c) => c.key === k)!;
              return <LineChart key={k} title={ch.label} unit={ch.unit} x={x} height={112}
                series={[{ key: k, label: ch.label, color: "var(--s1)", values: data?.channels[k] ?? [] }]} />;
            })}
            {source.live && (
              <div className="ops">
                <button onClick={() => act(() => source.command(id, { type: "replace", component: chosen.key }), `${chosen.label} on ${id} is being replaced`)}>
                  {chosen.service_action}
                </button>
                {spec.faults.filter((f) => f.component === chosen.key).map((f) => (
                  <button key={f.key} className="quiet" onClick={() => act(() => source.command(id, { type: "fault", fault: f.key }), `${f.label} started on ${id} for 24 operating hours`)}>
                    Simulate: {f.label.toLowerCase()}
                  </button>
                ))}
              </div>
            )}
          </>
        ) : (
          <>
            <header><h2>{id}</h2></header>
            <dl>
              <div><dt>Operating hour</dt><dd>{robot.hour}</dd></div>
              <div><dt>Charge</dt><dd>{Math.round(robot.battery_soc)}%</dd></div>
              <div><dt>Payload</dt><dd>{robot.payload_kg.toFixed(1)} kg</dd></div>
              <div><dt>Mean speed</dt><dd>{robot.speed_mps.toFixed(2)} m/s</dd></div>
              <div><dt>Anomaly score, alarm at 1</dt><dd>{robot.anomaly_score === null ? "paused" : robot.anomaly_score.toFixed(2)}</dd></div>
            </dl>
            <ul className="parts">
              {[...spec.components].sort((a, b) => (robot.components[a.key]?.rul_h ?? 999) - (robot.components[b.key]?.rul_h ?? 999)).map((c) => {
                const s = robot.components[c.key];
                return (
                  <li key={c.key}><button onClick={() => select(c.key)}>
                    <Status mark={levelMark(s?.level)}>{c.label}</Status><span>{s ? hours(s.rul_h) : "No estimate yet"}</span>
                  </button></li>
                );
              })}
            </ul>
            {source.live && (
              <div className="ops">
                <button className="quiet" onClick={() => act(() => source.command(id, { type: "workload", value: 1.8 }), `${id} now runs a heavy workload`)}>Heavy workload</button>
                <button className="quiet" onClick={() => act(() => source.command(id, { type: "workload", value: 0.9 }), `${id} is back to a normal workload`)}>Normal workload</button>
              </div>
            )}
          </>
        )}
      </aside>
    </div>
  );
}
