/**
 * Replays a recording of the real stack, for hosting the interface without a backend.
 * `benchmarks/record_demo.py` writes the file. Nothing here invents values.
 */
import type {
  Alert, DataSource, Fleet, Infrastructure, Model, RobotEvent, Spec, TrainingJob,
} from "./types";

interface RobotTrack {
  hour: number[]; in_service: boolean[]; age_h: number[][];
  channels: Record<string, number[]>;
  score: (number | null)[]; channel: (string | null)[];
  /** component -> [rul, low, high, risk, damage] per sample */
  components: Record<string, (number | null)[][]>;
}
interface Recording {
  start: number; step: number; samples: number; spec: Spec;
  robots: Record<string, RobotTrack>;
  alerts: Alert[]; events: RobotEvent[]; models: Model[]; training: TrainingJob[];
  infrastructure: { at: number; data: Infrastructure }[];
}

const RECORDED = "This is a recorded demo. Run the platform to use operator actions.";

export async function demoSource(url: string): Promise<DataSource> {
  const rec: Recording = await (await fetch(url)).json();
  // start while the load test has the most replicas running, with history behind it
  const busiest = rec.infrastructure.reduce((a, b) => b.data.replicas.length > a.data.replicas.length ? b : a);
  const first = Math.round((busiest.at - rec.start) / 1000 / rec.step);
  const opened = Date.now();
  const position = () => {
    const played = Math.floor((Date.now() - opened) / 1000 / rec.step);
    return first + (played % (rec.samples - first));
  };
  const recorded = (i: number) => rec.start + i * rec.step * 1000;
  /** Recorded timestamps are moved so that the current sample is "now". */
  const shift = (t: string | number) =>
    new Date(new Date(t).getTime() - recorded(position()) + Date.now()).toISOString();
  const level = (rul: number, risk: number) =>
    risk >= 0.5 ? "critical" as const : risk >= 0.15 || rul < 336 ? "warning" as const : null;
  const moved = (a: Alert): Alert => ({
    ...a, opened_at: shift(a.opened_at),
    acked_at: a.acked_at && shift(a.acked_at),
    resolved_at: a.resolved_at && new Date(a.resolved_at).getTime() <= recorded(position())
      ? shift(a.resolved_at) : null,
  });
  const past = (t: string) => new Date(t).getTime() <= recorded(position());

  const fleet = (): Fleet => {
    const i = position();
    const robots = Object.entries(rec.robots).map(([id, r]) => {
      const components: Fleet["robots"][number]["components"] = {};
      rec.spec.components.forEach((c, k) => {
        let j = i;
        while (j > 0 && r.components[c.key][j][0] === null) j--; // stopped for repair: last estimate
        const [rul, low, high, risk] = r.components[c.key][j] as number[];
        components[c.key] = {
          time: shift(recorded(j)), rul_h: rul, rul_low_h: low, rul_high_h: high, risk,
          age_h: r.age_h[i][k], level: level(rul, risk),
        };
      });
      return {
        id, last_telemetry: shift(recorded(i)), hour: r.hour[i], in_service: r.in_service[i],
        battery_soc: r.channels.battery_soc[i], payload_kg: r.channels.payload_kg[i],
        speed_mps: r.channels.speed_mps[i], anomaly_score: r.score[i],
        anomaly_channel: r.channel[i], components,
      };
    });
    const alerts = rec.alerts.filter((a) => past(a.opened_at)).map(moved)
      .filter((a) => !a.resolved_at)
      .sort((a, b) => a.severity.localeCompare(b.severity) || b.opened_at.localeCompare(a.opened_at));
    return { robots, alerts };
  };
  const range = (minutes: number) => {
    const end = position();
    const from = Math.max(0, end - Math.round((minutes * 60) / rec.step));
    const every = Math.max(1, Math.ceil((end - from) / 600));
    const out: number[] = [];
    for (let i = end; i >= from; i -= every) out.unshift(i);
    return out;
  };
  const refuse = () => Promise.reject(new Error(RECORDED));

  return {
    live: false,
    spec: async () => rec.spec,
    watchFleet(onData, onStatus) {
      onStatus(true);
      onData(fleet());
      const timer = setInterval(() => onData(fleet()), rec.step * 1000);
      return () => clearInterval(timer);
    },
    async telemetry(robot, minutes) {
      const r = rec.robots[robot];
      const at = range(minutes);
      const scored = at.filter((i) => r.score[i] !== null);
      return {
        time: at.map((i) => shift(recorded(i))), hour: at.map((i) => r.hour[i]),
        channels: Object.fromEntries(
          Object.entries(r.channels).map(([k, v]) => [k, at.map((i) => v[i])])),
        anomaly: {
          time: scored.map((i) => shift(recorded(i))), score: scored.map((i) => r.score[i]!),
        },
      };
    },
    async predictions(robot, component, minutes) {
      const track = rec.robots[robot].components[component];
      const at = range(minutes);
      return {
        predictions: at.filter((i) => track[i][0] !== null).map((i) => {
          const [rul_h, low_h, high_h, risk] = track[i] as number[];
          return { time: shift(recorded(i)), rul_h, low_h, high_h, risk };
        }),
        truth: at.filter((i) => track[i][4] !== null)
          .map((i) => ({ time: shift(recorded(i)), damage: track[i][4]! })),
      };
    },
    alerts: async () => rec.alerts.filter((a) => past(a.opened_at)).map(moved),
    events: async () => rec.events.filter((e) => past(e.time))
      .map((e) => ({ ...e, time: shift(e.time) })),
    models: async () => rec.models,
    training: async () => rec.training,
    async infrastructure() {
      const frames = rec.infrastructure;
      const now = recorded(position());
      const f = frames.findLast((x) => x.at <= now) ?? frames[0];
      const delta = Date.now() - f.at;
      const t = (s: string) => new Date(new Date(s).getTime() + delta).toISOString();
      return {
        ...f.data,
        replicas: f.data.replicas.map((r) => ({ ...r, time: t(r.time) })),
        history: f.data.history.map((h) => ({ ...h, time: t(h.time) })),
      };
    },
    csvUrl: () => null,
    signIn: refuse, signedIn: () => false, command: refuse, acknowledge: refuse,
    promote: refuse, train: refuse, loadTest: refuse,
  };
}
