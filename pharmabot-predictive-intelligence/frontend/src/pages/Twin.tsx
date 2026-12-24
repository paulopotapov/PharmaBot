import { useMemo, useState } from "react";
import { LineChart } from "../charts/LineChart";
import { useApp } from "../context";
import type { Robot } from "../data/types";
import { ago, hours, inText, percent, usePoll, worstLevel } from "../lib";
import { TwinView } from "../twin/TwinView";
import { Bars, RobotPicker, Status, levelMark, levelText } from "../ui";

const DAYS = 14;

export function Twin() {
  const { fleet, spec, source, robot: id, component, open, act } = useApp();
  const [seeThrough, setSeeThrough] = useState(false);
  const [explode, setExplode] = useState(0);
  const [resetKey, setResetKey] = useState(0);
  const [motion, setMotion] = useState(() => !matchMedia("(prefers-reduced-motion: reduce)").matches);
  /** Operating hour shown, or null for now. */
  const [past, setPast] = useState<number | null>(null);
  const now = fleet.robots.find((r) => r.id === id)!;
  const step = spec.step_seconds;
  const pace = Math.max(2000, step * 1000);
  const { data } = usePoll(() => source.telemetry(id, Math.ceil((72 * step) / 60)), pace, [id]);
  const timeline = usePoll(() => source.timeline(id, Math.ceil((DAYS * 24 * step) / 60)), 5 * pace, [id]);
  const why = usePoll(() => source.explanations(id), 10_000, [id]);

  const moments = timeline.data?.moments ?? [];
  const first = moments[0]?.hour ?? now.hour;
  const at = past === null ? undefined : moments.findLast((m) => m.hour <= past);
  /** The robot as it was: estimates of that hour, everything else from now. */
  const robot = useMemo<Robot>(() => !at ? now : {
    ...now, hour: at.hour, in_service: at.in_service, speed_mps: at.speed_mps, battery_soc: at.battery_soc,
    components: Object.fromEntries(Object.entries(now.components).map(([k, c]) => [k, { ...c, ...at.components[k] }])),
  }, [now, at]);

  const select = (key: string | null) => open("twin", id, key);
  const chosen = spec.components.find((c) => c.key === component);
  const state = chosen && robot.components[chosen.key];
  const mood = worstLevel(robot);
  const x = data ? data.hour.map((h) => h - (data.hour.at(-1) ?? 0)) : [];
  const fan = data?.channels.fan_rpm?.findLast((v) => v !== null) ?? 0;
  const reason = why.data?.find((e) => e.component === component);
  const events = timeline.data?.events ?? [];
  const span = Math.max(1, now.hour - first);
  const hourOf = (time: string) => now.hour - (new Date(now.last_telemetry).getTime() - new Date(time).getTime()) / 1000 / step;
  return (
    <div className="twin">
      <div className="twin-stage">
        <div className="twin-bar">
          <h1>Digital twin</h1>
          <RobotPicker robots={fleet.robots} value={id} onChange={(r) => { setPast(null); open("twin", r, component); }} />
          <Status mark={levelMark(mood, robot.in_service)}>{levelText(mood, robot.in_service)}</Status>
          {at && <span className="then">{Math.round(now.hour - at.hour)} operating hours ago</span>}
        </div>
        <TwinView robot={robot} components={spec.components} selected={component} onSelect={select}
          seeThrough={seeThrough} explode={explode} motion={motion && !at} fanRpm={now.in_service ? fan : 0} resetKey={resetKey} />
        <div className="twin-tools">
          <div className="history">
            <label htmlFor="when">History</label>
            <div>
              <input id="when" type="range" min={first} max={now.hour} step={1} value={past ?? now.hour}
                aria-valuetext={at ? `${Math.round(now.hour - at.hour)} operating hours ago` : "Now"}
                onChange={(e) => { const h = Number(e.target.value); setPast(h >= now.hour - 1 ? null : h); }} />
              {events.map((e) => ({ e, p: (hourOf(e.time) - first) / span })).filter(({ p }) => p > 0 && p < 1).map(({ e, p }) => (
                <i key={e.id} className={e.kind} style={{ left: `calc(8px + ${p} * (100% - 16px))` }}
                  title={`${spec.components.find((c) => c.key === e.component)?.label} ${e.kind === "failed" ? "failed" : "was replaced"}`} />
              ))}
            </div>
            <button className="quiet" disabled={past === null} onClick={() => setPast(null)}>Now</button>
          </div>
          <div className="views">
            <button className="quiet" onClick={() => setResetKey((n) => n + 1)}>Reset view</button>
            <label className="check"><input type="checkbox" checked={seeThrough} onChange={(e) => setSeeThrough(e.target.checked)} />See-through shell</label>
            <label className="check"><input type="checkbox" checked={motion} onChange={(e) => setMotion(e.target.checked)} />Moving parts</label>
            <label className="slider">Exploded view
              <input type="range" min={0} max={1} step={0.01} value={explode} onChange={(e) => setExplode(Number(e.target.value))} />
            </label>
          </div>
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
              <span>{at ? "estimated life left at that hour" : `estimated life left, 80% range ${Math.round(state.rul_low_h)} to ${Math.round(state.rul_high_h)} operating hours`}</span>
            </div>
            <dl>
              <div><dt>Risk of failure within 7 days</dt><dd>{percent(state.risk)}</dd></div>
              {!at && <div><dt>Hours since installed</dt><dd>{Math.round(state.age_h)} of typically {chosen.mean_life_h}</dd></div>}
              {!at && state.data_share < 0.95 && <div><dt>Readings behind this estimate</dt><dd>{percent(state.data_share)}</dd></div>}
            </dl>
            {!at && reason && state.level && (
              <section className="why">
                <h3>Why this estimate</h3>
                <Bars rows={reason.parts.filter((p) => p.share >= 0.03).slice(0, 5).map((p) => ({ key: p.key, label: p.label, value: p.share }))} format={(v) => percent(v)} />
                <p className="hint">Share of the {Math.round(reason.healthy_h - reason.rul_h)} hours the model takes off a robot with nearly new parts. It shows what the model reacts to, which is not always the cause.</p>
                <p><b>Inspect:</b> {reason.inspect}.</p>
              </section>
            )}
            {chosen.channels.map((k) => {
              const ch = spec.channels.find((c) => c.key === k)!;
              return <LineChart key={k} title={ch.label} unit={ch.unit} x={x} height={112}
                series={[{ key: k, label: ch.label, color: "var(--s1)", values: data?.channels[k] ?? [] }]} />;
            })}
            <PartLog events={events.filter((e) => e.component === chosen.key)} />
            {source.live && (
              <div className="ops">
                <button onClick={() => act(() => source.createOrder(id, chosen.key), `Work order created: ${inText(chosen.service_action)} on ${id}`)}>
                  Create work order
                </button>
                {spec.faults.filter((f) => f.component === chosen.key).map((f) => (
                  <button key={f.key} className="quiet" onClick={() => act(() => source.command(id, { type: "fault", fault: f.key }), `${f.label} started on ${id} for 24 operating hours`)}>
                    Simulate: {inText(f.label)}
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
              <div><dt>Charge</dt><dd>{robot.battery_soc === null ? "–" : `${Math.round(robot.battery_soc)}%`}</dd></div>
              <div><dt>Mean speed</dt><dd>{robot.speed_mps === null ? "–" : `${robot.speed_mps.toFixed(2)} m/s`}</dd></div>
              {!at && <div><dt>Payload</dt><dd>{robot.payload_kg === null ? "–" : `${robot.payload_kg.toFixed(1)} kg`}</dd></div>}
              {!at && <div><dt>Anomaly score, alarm at 1</dt><dd>{robot.anomaly_score === null ? "paused" : robot.anomaly_score.toFixed(2)}</dd></div>}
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
            <PartLog events={events.slice(0, 6)} named />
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

function PartLog({ events, named }: { events: { id: number; kind: string; component: string; time: string; age_h: number }[]; named?: boolean }) {
  const { spec } = useApp();
  if (!events.length) return null;
  return (
    <section>
      <h3>Replacements and failures</h3>
      <ul className="part-log">
        {events.map((e) => (
          <li key={e.id}>
            <Status mark={e.kind === "failed" ? "critical" : "good"}>{named && `${spec.components.find((c) => c.key === e.component)?.label} `}{e.kind === "failed" ? (named ? "failed" : "Failed") : (named ? "replaced" : "Replaced")}</Status>
            <small>after {Math.round(e.age_h)} h, {ago(e.time)}</small>
          </li>
        ))}
      </ul>
    </section>
  );
}
