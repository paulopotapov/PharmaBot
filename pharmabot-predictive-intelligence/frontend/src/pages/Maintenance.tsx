import { type FormEvent, useMemo, useState } from "react";
import { LineChart } from "../charts/LineChart";
import { useApp } from "../context";
import type { Component, ComponentState, PlanRules, PolicyResult, WorkOrder } from "../data/types";
import { ago, euros, impact, inText, percent, robotRisk, usePoll } from "../lib";
import { Bars, Figure, Panel, RangePicker, Status, Tabs, levelMark, levelText } from "../ui";

const VIEWS = { forecast: "Forecast", orders: "Work orders", plan: "Planning", impact: "Cost and impact" };
type View = keyof typeof VIEWS;

export function Maintenance() {
  const [view, setView] = useState<View>("forecast");
  const Body = { forecast: Forecast, orders: Orders, plan: Planning, impact: Impact }[view];
  return (
    <div className="page analysis-page">
      <div className="toolbar"><h1>Predictive maintenance</h1><Tabs label="Maintenance views" tabs={VIEWS} value={view} onChange={setView} /></div>
      <Body />
    </div>
  );
}

// --- forecast --------------------------------------------------------------------------------
interface Row { robot: string; c: Component; s: ComponentState }

function Forecast() {
  const { fleet, spec, source, robot, component, open, act } = useApp();
  const [days, setDays] = useState(14);
  const rows = useMemo<Row[]>(() => fleet.robots.flatMap((r) =>
    spec.components.filter((c) => r.components[c.key]).map((c) => ({ robot: r.id, c, s: r.components[c.key] })))
    .sort((a, b) => a.s.rul_h - b.s.rul_h), [fleet, spec]);
  const orders = usePoll(() => source.workOrders(), 5000, []);
  const ordered = new Set(orders.data?.filter((o) => !o.done_at).map((o) => o.robot_id + o.component));
  const key = component ?? rows.find((r) => r.robot === robot)?.c.key ?? "battery";
  const label = spec.components.find((c) => c.key === key)!.label;
  const step = spec.step_seconds;
  const minutes = Math.ceil((days * 24 * step) / 60);
  const history = usePoll(() => source.predictions(robot, key, minutes), Math.max(4000, step * 1000), [robot, key, days]);
  const x = (times: { time: string }[]) => {
    const end = new Date(times.at(-1)?.time ?? 0).getTime();
    return times.map((t) => (new Date(t.time).getTime() - end) / 1000 / step);
  };
  const p = history.data?.predictions ?? [];
  const t = history.data?.truth ?? [];
  return (
    <div className="grid maintenance">
      <Panel title="Soonest expected failures">
        <div className="scroll"><table className="ranking">
          <thead><tr><th scope="col">Component</th><th scope="col">Life left, 80% range <small>0 to 30 days</small></th><th scope="col">Risk in 7 days</th><th /></tr></thead>
          <tbody>
            {rows.slice(0, 16).map((r) => (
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
                <td className="num">{ordered.has(r.robot + r.c.key) ? <small>Ordered</small> : source.live && r.s.level && (
                  <button className="quiet small" onClick={(e) => { e.stopPropagation(); act(async () => { await source.createOrder(r.robot, r.c.key); orders.reload(); }, `Work order created for ${r.robot}`); }}>Order</button>
                )}</td>
              </tr>
            ))}
          </tbody>
        </table></div>
        <p className="hint">{levelText("critical")}: risk of at least 50% within 7 days. {levelText("warning")}: risk of at least 15%, or under 14 days of life left.</p>
      </Panel>
      <Panel title={`${robot}, ${inText(label)}`} aside={<RangePicker days={days} onChange={setDays} />}>
        {history.error && <p className="error">{history.error}</p>}
        <LineChart title="Predicted life left" unit="h" x={x(p)} height={240} domain={[0, 720]}
          band={{ low: p.map((v) => v.low_h), high: p.map((v) => v.high_h), label: "80% range" }}
          series={[{ key: "rul", label: "Prediction", color: "var(--s1)", values: p.map((v) => v.rul_h) }]}
          empty="No predictions in this range" />
        <LineChart title="Risk of failure within 7 days" unit="%" x={x(p)} height={130} domain={[0, 100]}
          series={[{ key: "risk", label: "Risk", color: "var(--s4)", values: p.map((v) => v.risk * 100) }]} />
        <LineChart title="Actual wear in the simulator" unit="%" x={x(t)} height={130} domain={[0, 100]}
          series={[{ key: "damage", label: "Wear", color: "var(--s2)", values: t.map((v) => v.damage * 100) }]}
          note={<small className="hint">Hidden from the models, shown to check them. A part fails at 100%.</small>} />
      </Panel>
    </div>
  );
}

// --- work orders -----------------------------------------------------------------------------
const PRIORITY = { 1: "Urgent", 2: "Soon", 3: "Planned" } as const;
const KIND = { predictive: "Predicted", preventive: "Scheduled", corrective: "After a failure" };

function Orders() {
  const { spec, source, act } = useApp();
  const orders = usePoll(() => source.workOrders(), 3000, []);
  const parts = usePoll(() => source.spareParts(), 5000, []);
  const events = usePoll(() => source.events(), 5000, []);
  const label = (k: string) => spec.components.find((c) => c.key === k)?.label ?? k;
  const open = orders.data?.filter((o) => !o.done_at) ?? [];
  const closed = orders.data?.filter((o) => o.done_at) ?? [];
  const move = (o: WorkOrder, step: "start" | "cancel", done: string) =>
    act(async () => { await source.moveOrder(o.id, step); orders.reload(); }, done);
  return (
    <div className="grid maintenance">
      <div className="stack-col">
        <Panel title="Open work orders" aside={<span className="count">{open.length}</span>}>
          {open.length === 0 && <p className="empty">No open work orders. Create one from the forecast or the digital twin.</p>}
          <ul className="orders">
            {open.map((o) => (
              <li key={o.id}>
                <Status mark={o.priority === 1 ? "critical" : o.priority === 2 ? "warning" : "good"}>{PRIORITY[o.priority]}</Status>
                <div><b>{o.robot_id}, {inText(label(o.component))}</b><small>{o.reason}</small></div>
                <span className="actions">
                  {o.status === "started" ? <small>In the workshop</small> : source.live && (
                    <><button onClick={() => move(o, "start", `${o.robot_id} is being repaired`)}>Start</button>
                      <button className="quiet" onClick={() => move(o, "cancel", "Work order cancelled")}>Cancel</button></>
                  )}
                </span>
              </li>
            ))}
          </ul>
          <p className="hint">Starting an order stops the robot for eight operating hours. The order closes when the robot reports the new part.</p>
        </Panel>
        <Panel title="Closed orders">
          <table className="log">
            <tbody>
              {closed.slice(0, 12).map((o) => (
                <tr key={o.id}>
                  <th scope="row">{o.robot_id}</th><td>{label(o.component)}</td><td>{KIND[o.kind]}</td>
                  <td>{o.status === "cancelled" ? "Cancelled" : <Status mark={o.outcome === "in time" ? "good" : "critical"}>{o.outcome === "in time" ? "In time" : "Failed first"}</Status>}</td>
                  <td className="num">{ago(o.done_at!)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {closed.length === 0 && <p className="empty">Nothing closed yet.</p>}
        </Panel>
      </div>
      <div className="stack-col">
        <Panel title="Spare parts">
          <table className="log">
            <thead><tr><th scope="col">Part</th><th scope="col">In stock</th><th scope="col">Reorder at</th><th /></tr></thead>
            <tbody>
              {parts.data?.map((p) => (
                <tr key={p.component}>
                  <th scope="row">{label(p.component)}</th>
                  <td><Status mark={p.stock === 0 ? "critical" : p.stock <= p.reorder_at ? "warning" : "good"}>{p.stock}</Status></td>
                  <td>{p.reorder_at}</td>
                  <td className="num">{source.live && (
                    <button className="quiet small" onClick={() => act(async () => { await source.setStock(p.component, p.stock + 1, p.reorder_at); parts.reload(); }, `One more ${inText(label(p.component))} in stock`)}>Add one</button>
                  )}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Panel>
        <Panel title="Replacements and failures">
          <table className="log">
            <tbody>
              {events.data?.slice(0, 12).map((e) => (
                <tr key={e.id}>
                  <th scope="row"><Status mark={e.kind === "failed" ? "critical" : "good"}>{e.robot_id}</Status></th>
                  <td>{label(e.component)} {e.kind}</td>
                  <td className="num">after {Math.round(e.age_h)} h</td><td className="num">{ago(e.time)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Panel>
      </div>
    </div>
  );
}

// --- planning --------------------------------------------------------------------------------
const FIELDS: { key: keyof PlanRules; label: string; min: number; max: number }[] = [
  { key: "technicians", label: "Parts per shift", min: 1, max: 10 },
  { key: "min_on_duty", label: "Robots that must stay on duty", min: 0, max: 2000 },
  { key: "downtime_cost_h", label: "Cost of a stopped robot, € per hour", min: 0, max: 100000 },
  { key: "failure_stop_h", label: "Stop after a failure, hours", min: 0, max: 1000 },
];

function Planning() {
  const { spec, source, open, fleet, act } = useApp();
  const [rules, setRules] = useState<PlanRules>({ technicians: 1, min_on_duty: Math.max(0, fleet.robots.length - 2), downtime_cost_h: 40, failure_stop_h: 24 });
  const plan = usePoll(() => source.plan(rules), 15_000, [rules]);
  const parts = usePoll(() => source.spareParts(), 5000, []);
  const label = (k: string) => spec.components.find((c) => c.key === k)?.label ?? k;
  const submit = (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const f = new FormData(e.currentTarget);
    setRules(Object.fromEntries(FIELDS.map((k) => [k.key, Number(f.get(k.key))])) as unknown as PlanRules);
  };
  const visits = plan.data?.visits ?? [];
  const perDay = 24 / (plan.data?.shift_hours ?? 8);
  const planned = visits.filter((v) => v.shift !== null);
  const used = (c: string) => planned.filter((v) => v.component === c).length;
  const left = visits.filter((v) => v.shift === null);
  const out = (c: string) => used(c) >= (parts.data?.find((p) => p.component === c)?.stock ?? Infinity);
  const noStock = left.filter((v) => out(v.component));
  const noNeed = left.filter((v) => !out(v.component));
  const name = (v: typeof visits[number]) => `${v.robot} ${inText(label(v.component))} (${percent(v.failure_chance)} chance to fail)`;
  const days = [...new Set(planned.map((v) => Math.floor(v.shift! / perDay)))];
  return (
    <>
      <Panel title="Rules for the next 14 operating days">
        <form className="train" onSubmit={submit}>
          {FIELDS.map((f) => (
            <label className="field" key={f.key}>{f.label}
              <input name={f.key} type="number" min={f.min} max={f.max} defaultValue={rules[f.key]} disabled={!source.live} required />
            </label>
          ))}
          {source.live && <button type="submit">Plan again</button>}
        </form>
        <p className="hint">The planner weighs the chance of an earlier failure against the life thrown away by going too soon. It respects the parts in stock, and robots with several worn parts are stopped once. Costs are assumptions: enter your own.</p>
      </Panel>
      <Panel title="Best shift for every part at risk">
        {plan.error && <p className="error">{plan.error}</p>}
        {!plan.data && !plan.error && <p className="empty">Planning</p>}
        {plan.data && visits.length === 0 && <p className="empty">No part needs a visit yet.</p>}
        <ol className="schedule">
          {days.map((d) => (
            <li key={d}>
              <h3>{d === 0 ? "Today" : d === 1 ? "Tomorrow" : `In ${d} days`}</h3>
              <ul>
                {planned.filter((v) => Math.floor(v.shift! / perDay) === d).map((v) => (
                  <li key={v.robot + v.component}>
                    <small>Shift {(v.shift! % perDay) + 1}</small>
                    <button className="link" onClick={() => open("twin", v.robot, v.component)}>{v.robot}, {inText(label(v.component))}</button>
                    <span>{percent(v.failure_chance)} chance to fail before</span>
                    {source.live && <button className="quiet small" onClick={() => act(() => source.createOrder(v.robot, v.component), `Work order created for ${v.robot}`)}>Order</button>}
                  </li>
                ))}
              </ul>
            </li>
          ))}
        </ol>
        {noStock.length > 0 && <p className="hint"><b>Waiting for a spare part:</b> {noStock.map(name).join(", ")}. Add stock under Work orders and plan again.</p>}
        {noNeed.length > 0 && <p className="hint">Not worth a visit within 14 days: {noNeed.map(name).join(", ")}.</p>}
      </Panel>
    </>
  );
}

// --- cost and impact -------------------------------------------------------------------------
const POLICY = { corrective: "Repair after a failure", preventive: "Replace by age", predictive: "Replace when predicted" };
const rule = (p: PolicyResult) =>
  p.policy === "corrective" ? "Wait for the failure" : p.policy === "preventive" ? `At ${percent(p.age_share)} of the typical life`
    : `Below ${p.life_h} h of predicted life, or ${percent(p.risk)} risk`;

function Impact() {
  const { source, fleet } = useApp();
  const { data } = usePoll(() => source.evaluation(), 3_600_000, []);
  const results = data?.policies.policies;
  const of = (k: PolicyResult["policy"]) => results?.find((p) => p.policy === k);
  const avoided = of("predictive") && of("corrective") ? 1 - of("predictive")!.failures / of("corrective")!.failures : 0;
  const now = fleet.robots.reduce((n, r) => n + robotRisk(r), 0) / fleet.robots.length;
  const [i, setI] = useState({ robots: fleet.robots.length, downtimeCost: 40, failureChance: Math.round(100 * now), failureHours: 24 });
  const out = impact({ ...i, failureChance: i.failureChance / 100, avoided, plannedHours: 8 });
  const field = (key: keyof typeof i, label: string, max: number) => (
    <label className="field">{label}
      <input type="number" min={0} max={max} value={i[key]} onChange={(e) => setI({ ...i, [key]: Math.min(max, Math.max(0, Number(e.target.value))) })} />
    </label>
  );
  return (
    <>
      <Panel title="What would failures cost in one week?">
        <div className="train">
          {field("robots", "Robots", 100000)}
          {field("downtimeCost", "Cost of a stopped robot, € per hour", 100000)}
          {field("failureChance", "Chance that a robot fails this week, %", 100)}
          {field("failureHours", "Stop after a failure, hours", 1000)}
        </div>
        <div className="kpis inset">
          <Figure label="Expected failures" value={out.failures.toFixed(1)} />
          <Figure label="Hours stopped" value={Math.round(out.hours)} />
          <Figure label="Cost of downtime" value={euros(out.cost)} />
          {avoided > 0 && <Figure label="Acting on predictions" value={euros(out.costAfter)} mark="good" note={`${avoided > 0.99 ? "Over 99%" : percent(avoided)} fewer failures, planned stops of 8 h instead`} />}
        </div>
        <p className="hint">The chance starts at the fleet's current average. {avoided > 0 && "The share of avoided failures comes from the simulated year below. "}Parts and labour are not included here.</p>
      </Panel>
      {data && results && (
        <Panel title="One simulated year under three maintenance policies">
          <div className="scroll"><table className="models">
            <thead><tr><th scope="col">Policy</th><th scope="col">Rule</th><th scope="col">Failures</th><th scope="col">Parts used</th><th scope="col">Planned stops</th><th scope="col">Availability</th><th scope="col">Cost</th></tr></thead>
            <tbody>
              {results.map((p) => (
                <tr key={p.policy} className={p.policy === "predictive" ? "champion" : ""}>
                  <th scope="row">{POLICY[p.policy]}</th><td>{rule(p)}</td>
                  <td className="num">{p.failures.toFixed(1)}</td><td className="num">{p.parts.toFixed(1)}</td>
                  <td className="num">{p.planned_visits.toFixed(1)}</td><td className="num">{percent(p.availability, 1)}</td>
                  <td className="num">{euros(p.cost)}</td>
                </tr>
              ))}
            </tbody>
          </table></div>
          <h3>Cost per robot and year</h3>
          <Bars rows={results.map((p) => ({ key: p.policy, label: POLICY[p.policy], value: p.cost, mark: p.policy === "predictive" }))} format={euros} />
          <p className="hint">Per robot, average of {data.policies.robots} simulated robots over {data.policies.hours} operating hours. Every rule was tuned on other robots first. Assumed: {euros(data.policies.assumptions.downtime_cost_h)} per stopped hour, {data.policies.assumptions.planned_stop_h} h for a planned stop, {data.policies.assumptions.failure_stop_h} h after a failure, {euros(data.policies.assumptions.part_cost)} per part.</p>
        </Panel>
      )}
    </>
  );
}
