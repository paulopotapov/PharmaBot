/**
 * Replays a recording of the real stack, for hosting the interface without a backend.
 * `benchmarks/record_demo.py` writes the file. Nothing here invents values.
 */
import { levelOf } from "../lib";
import type {
  Alert, DataSource, Drift, Evaluation, Explanation, Fleet, Infrastructure, Model, Moment, Plan, Quality,
  RobotEvent, SparePart, Spec, TrainingJob, WorkOrder,
} from "./types";

interface RobotTrack {
  hour: number[]; in_service: boolean[]; age_h: number[][];
  channels: Record<string, (number | null)[]>;
  score: (number | null)[]; channel: (string | null)[];
  /** component -> [rul, low, high, risk, damage] per sample */
  components: Record<string, (number | null)[][]>;
}
/** What the platform answered at one moment of the recording. */
interface Office {
  at: number; explanations: Explanation[]; quality: Quality[]; orders: WorkOrder[]; parts: SparePart[];
  plan: Plan; drift: Drift[];
  /** robot -> component -> share of real readings */ shares: Record<string, Record<string, number>>;
}
interface Recording {
  start: number; step: number; samples: number; spec: Spec;
  robots: Record<string, RobotTrack>;
  alerts: Alert[]; events: RobotEvent[]; models: Model[]; training: TrainingJob[];
  infrastructure: { at: number; data: Infrastructure }[]; office: Office[]; evaluation: Evaluation;
}

const RECORDED = "This is a recorded demo. Run the platform to use operator actions.";

/** The recording comes from inside the page in the single-file demo, and from the server otherwise. */
async function loadRecording(url: string): Promise<Recording> {
  const inside = document.getElementById("recording")?.textContent;
  if (!inside) return (await fetch(url)).json();
  const packed = Uint8Array.from(atob(inside), (c) => c.charCodeAt(0));
  return new Response(new Blob([packed]).stream().pipeThrough(new DecompressionStream("gzip"))).json();
}

export async function demoSource(url: string): Promise<DataSource> {
  const rec = await loadRecording(url);
  // start while the load test is at its busiest, with history behind it
  const work = (f: { data: Infrastructure }) => f.data.replicas.reduce((sum, r) => sum + r.rate, 0);
  const busiest = rec.infrastructure.reduce((a, b) => work(b) > work(a) ? b : a);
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
  const moved = (a: Alert): Alert => ({
    ...a, opened_at: shift(a.opened_at),
    acked_at: a.acked_at && shift(a.acked_at),
    resolved_at: a.resolved_at && new Date(a.resolved_at).getTime() <= recorded(position())
      ? shift(a.resolved_at) : null,
  });
  const office = (): Office => rec.office.findLast((o) => o.at <= recorded(position())) ?? rec.office[0];
  const past = (t: string) => new Date(t).getTime() <= recorded(position());

  const fleet = (): Fleet => {
    const i = position();
    const { shares } = office();
    const robots = Object.entries(rec.robots).map(([id, r]) => {
      const components: Fleet["robots"][number]["components"] = {};
      rec.spec.components.forEach((c, k) => {
        let j = i;
        while (j > 0 && r.components[c.key][j][0] === null) j--; // stopped for repair: last estimate
        const [rul, low, high, risk] = r.components[c.key][j] as number[];
        components[c.key] = {
          time: shift(recorded(j)), rul_h: rul, rul_low_h: low, rul_high_h: high, risk,
          age_h: r.age_h[i][k], level: levelOf(rul, risk),
          data_share: shares[id]?.[c.key] ?? 1,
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
  const range = (minutes: number, points = 600) => {
    const end = position();
    const from = Math.max(0, end - Math.round((minutes * 60) / rec.step));
    const every = Math.max(1, Math.ceil((end - from) / points));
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
    async timeline(robot, minutes) {
      const r = rec.robots[robot];
      const moments = range(minutes, 240).map((i): Moment => {
        const components: Moment["components"] = {};
        for (const [key, track] of Object.entries(r.components)) {
          const [rul_h, , , risk] = track[i];
          if (rul_h !== null && risk !== null) components[key] = { rul_h, risk, level: levelOf(rul_h, risk) };
        }
        return {
          time: shift(recorded(i)), hour: r.hour[i], in_service: r.in_service[i], components,
          speed_mps: r.channels.speed_mps[i], battery_soc: r.channels.battery_soc[i],
        };
      });
      const events = rec.events.filter((e) => e.robot_id === robot && past(e.time))
        .map((e) => ({ ...e, time: shift(e.time) }));
      return { moments, events };
    },
    explanations: async (robot) => office().explanations.filter((e) => e.robot_id === robot),
    quality: async () => office().quality,
    workOrders: async () => office().orders.map((o) => ({
      ...o, created_at: shift(o.created_at), done_at: o.done_at && shift(o.done_at),
    })),
    spareParts: async () => office().parts,
    plan: async () => office().plan,
    evaluation: async () => rec.evaluation,
    drift: async () => office().drift,
    audit: async () => [],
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
    promote: refuse, rollback: refuse, createOrder: refuse, moveOrder: refuse, setStock: refuse, train: refuse, loadTest: refuse,
  };
}
