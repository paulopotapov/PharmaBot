import { useState } from "react";
import { LineChart } from "../charts/LineChart";
import { useApp } from "../context";
import { usePoll } from "../lib";
import { Panel, RangePicker, RobotPicker } from "../ui";

const GROUPS = [
  { key: "motors", title: "Motors and wheels" }, { key: "battery", title: "Battery" },
  { key: "electronics", title: "LiDAR and computer" }, { key: "operation", title: "Operation" },
];

export function Telemetry() {
  const { fleet, spec, source, robot, open } = useApp();
  const [days, setDays] = useState(7);
  const minutes = Math.ceil((days * 24 * spec.step_seconds) / 60);
  const { data, error } = usePoll(() => source.telemetry(robot, minutes), Math.max(2000, spec.step_seconds * 1000), [robot, days]);
  const last = data?.hour.at(-1) ?? 0;
  const x = data?.hour.map((h) => h - last) ?? [];
  const end = new Date(data?.time.at(-1) ?? 0).getTime();
  const ax = data?.anomaly.time.map((t) => (new Date(t).getTime() - end) / 1000 / spec.step_seconds) ?? [];
  // the score pauses after a repair, but the axis still ends now, like the charts below
  const scored = ax.length > 0;
  const csv = source.csvUrl(robot, minutes);
  return (
    <div className="page">
      <div className="toolbar">
        <h1>Live telemetry</h1>
        <RobotPicker robots={fleet.robots} value={robot} onChange={(r) => open("telemetry", r)} />
        <RangePicker days={days} onChange={setDays} />
        {csv && <a className="button quiet" href={csv} download>Download CSV</a>}
      </div>
      {error && <p className="error">{error}</p>}
      <Panel title="Anomaly score">
        <LineChart title="How unusual the last hours look compared with the robot's own recent baseline" unit="" height={150}
          x={scored ? [...ax, 0] : ax} domain={[0, null]} threshold={{ value: 1, label: "Alarm" }}
          series={[{ key: "score", label: "Score", color: "var(--s1)", values: scored ? [...data!.anomaly.score, null] : [] }]}
          empty="Paused: the score restarts 48 operating hours after a repair" />
      </Panel>
      {GROUPS.map((g) => (
        <Panel key={g.key} title={g.title}>
          <div className="charts">
            {spec.channels.filter((c) => c.group === g.key).map((c) => (
              <LineChart key={c.key} title={c.label} unit={c.unit} x={x}
                series={[{ key: c.key, label: c.label, color: "var(--s1)", values: data?.channels[c.key] ?? [] }]} />
            ))}
          </div>
        </Panel>
      ))}
      <p className="hint">One sample summarises one operating hour. The simulator produces one every {spec.step_seconds} seconds.</p>
    </div>
  );
}
