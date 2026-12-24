export type Level = "critical" | "warning" | null;

export interface Channel {
  key: string; label: string; unit: string; group: string; low: number; high: number;
}
export interface Component {
  key: string; label: string; mean_life_h: number; channels: string[]; service_action: string;
  inspect: string;
}
export interface Spec {
  channels: Channel[]; components: Component[];
  faults: { key: string; label: string; component: string; held_out: boolean }[];
  step_seconds: number; mlflow_url: string | null;
}
export interface ComponentState {
  time: string; rul_h: number; rul_low_h: number; rul_high_h: number;
  risk: number; age_h: number; level: Level; /** Share of real readings behind the estimate. */ data_share: number;
}
export interface Robot {
  id: string; last_telemetry: string; hour: number; in_service: boolean;
  battery_soc: number | null; payload_kg: number | null; speed_mps: number | null; anomaly_score: number | null;
  anomaly_channel: string | null; components: Record<string, ComponentState>;
}
export interface Alert {
  id: number; robot_id: string; component: string; kind: "wear" | "anomaly" | "failure" | "sensor";
  severity: "warning" | "critical"; message: string;
  opened_at: string; acked_at: string | null; resolved_at: string | null;
}
export interface Fleet { robots: Robot[]; alerts: Alert[] }
export interface Telemetry {
  time: string[]; hour: number[]; channels: Record<string, (number | null)[]>;
  anomaly: { time: string[]; score: number[] };
}
export interface PredictionPoint { time: string; rul_h: number; low_h: number; high_h: number; risk: number }
export interface PredictionHistory {
  predictions: PredictionPoint[]; truth: { time: string; damage: number }[];
}
export interface RobotEvent {
  id: number; time: string; robot_id: string; kind: "failed" | "replaced";
  component: string; age_h: number;
}
export interface Moment {
  time: string; hour: number; in_service: boolean; speed_mps: number | null; battery_soc: number | null;
  components: Record<string, { rul_h: number; risk: number; level: Level }>;
}
export interface Timeline { moments: Moment[]; events: RobotEvent[] }
export interface Explanation {
  robot_id: string; component: string; time: string; healthy_h: number; rul_h: number;
  parts: { key: string; label: string; hours: number; share: number }[]; inspect: string;
}
export interface Quality {
  robot_id: string; samples: number; hours: number; missing_share: number; impossible: number;
  missing: Record<string, number>;
}
export interface WorkOrder {
  id: number; robot_id: string; component: string; kind: "predictive" | "preventive" | "corrective";
  priority: 1 | 2 | 3; status: "open" | "started" | "done" | "cancelled"; reason: string;
  created_at: string; started_at: string | null; done_at: string | null; outcome: string | null;
}
export interface SparePart { component: string; stock: number; reorder_at: number }
export interface PlanRules {
  technicians: number; min_on_duty: number; downtime_cost_h: number; failure_stop_h: number;
}
export interface Plan {
  shift_hours: number; shifts: number;
  visits: { robot: string; component: string; shift: number | null; failure_chance: number }[];
}
export interface Drift { channel: string; time: string; psi: number; psi_limit: number; samples: number }
export interface AuditEntry {
  id: number; time: string; action: string; target: string | null; detail: Record<string, unknown>;
}
export interface Alarms {
  failures: number; warned_a_day_ahead: number; median_lead_h: number; false_alarms_per_robot_month: number;
}
export interface PrognosisMetrics {
  mae_h: number; mae_last30d_h: number; rmse_last30d_h: number; median_ae_last30d_h: number;
  bias_last72h_h: number; risk_pr_auc: number; risk_roc_auc: number; brier: number;
  calibration_error: number; interval_coverage: number; interval_coverage_last30d: number;
  per_component_mae_last30d_h: Record<string, number>;
  per_component_coverage_last30d: Record<string, number>;
  scatter?: [number, number, number][]; reliability?: [number, number, number][]; alarms?: Alarms;
}
type Regime = Pick<PrognosisMetrics, "mae_h" | "mae_last30d_h" | "bias_last72h_h" | "risk_pr_auc" | "brier"
  | "calibration_error" | "interval_coverage" | "interval_coverage_last30d"> & { alarms: Alarms };
export interface PolicyResult {
  policy: "corrective" | "preventive" | "predictive"; age_share?: number; life_h?: number; risk?: number;
  failures: number; parts: number; planned_visits: number; hours_stopped: number; availability: number;
  cost: number; cost_spread: number;
}
/** Benchmarks of the shipped models, written by benchmarks/evaluate_models.py. */
export interface Evaluation {
  conditions: {
    prognosis: Record<string, { label: string; models: Record<string, Regime> }>;
    anomaly: Record<string, AnomalyMetrics>;
  };
  speed: {
    batch?: number; // the recording of version 2 has none, it used 256
    models: Record<string, {
      latency_ms_p50: number; latency_ms_p95: number; windows_per_second: number;
      memory_mb: number; file_mb: number;
    }>;
  };
  explanations: {
    model: string; windows: number; life_returned_by_top_input_h: number;
    life_returned_by_another_input_h: number; rank_agreement_with_integrated_gradients: number | null;
    mean_share: Record<string, Record<string, number>>;
    permutation_importance_h: Record<string, Record<string, number>>;
  };
  policies: {
    robots: number; hours: number; policies: PolicyResult[];
    assumptions: { downtime_cost_h: number; planned_stop_h: number; failure_stop_h: number; part_cost: number };
  };
  dataset: { sha256: string; robot_hours: number; failures: number; missing_share: number; robots: number };
}
export interface AnomalyMetrics {
  roc_auc: number; pr_auc: number; recall: number; false_alarm_rate: number;
  recall_by_fault: Record<string, number | null>; alarms_on_broken_sensors?: number;
}
/** Of the acceptance checks: `gate` for models trained here, `final_evaluation` for shipped ones. */
interface Verdict { passed: boolean; reason: string }
export interface Model {
  id: number; task: "prognosis" | "anomaly"; name: string;
  stage: "champion" | "candidate" | "archived" | "baseline";
  metrics: { test: PrognosisMetrics & AnomalyMetrics; shared_eval?: PrognosisMetrics;
    seeds?: { runs: number; mae_last30d_h: [number, number] } };
  curve: Record<string, number>[];
  meta: {
    parameters?: number; train_seconds?: number;
    gate?: Verdict; final_evaluation?: Verdict; config?: { robots: number; epochs: number };
  };
  mlflow_run_id: string | null; created_at: string; promoted_at: string | null;
}
export interface TrainingJob {
  id: number; status: "queued" | "running" | "succeeded" | "failed";
  config: { model: string; robots: number; epochs: number };
  progress: Record<string, number>[]; message: string | null; model_id: number | null;
  created_at: string;
}
export interface Autoscaler {
  service: string; min: number; max: number; current: number; desired: number;
  cpu_pct: number | null; cpu_target_pct: number;
}
export interface ServiceSample {
  time: string; service: string; instance: string; cpu_pct: number; memory_mb: number;
  rate: number; lag: number;
}
export interface Infrastructure {
  replicas: ServiceSample[];
  history: { time: string; service: string; replicas: number; rate: number; cpu_pct: number; lag: number }[];
  database: {
    telemetry_rows: number; telemetry_bytes: number; database_bytes: number;
    chunks: number; compressed_chunks: number; load_robots: number;
  };
  broker_connected: boolean;
  autoscalers: Autoscaler[] | null;
}
export type Command =
  | { type: "replace"; component: string }
  | { type: "fault"; fault: string }
  | { type: "workload"; value: number };
export interface TrainingRequest { model: string; robots: number; epochs: number }

export interface DataSource {
  readonly live: boolean;
  spec(): Promise<Spec>;
  watchFleet(onData: (f: Fleet) => void, onStatus: (connected: boolean) => void): () => void;
  telemetry(robot: string, minutes: number): Promise<Telemetry>;
  predictions(robot: string, component: string, minutes: number): Promise<PredictionHistory>;
  alerts(): Promise<Alert[]>;
  events(): Promise<RobotEvent[]>;
  timeline(robot: string, minutes: number): Promise<Timeline>;
  explanations(robot: string): Promise<Explanation[]>;
  quality(minutes: number): Promise<Quality[]>;
  workOrders(): Promise<WorkOrder[]>;
  spareParts(): Promise<SparePart[]>;
  plan(rules: PlanRules): Promise<Plan>;
  evaluation(): Promise<Evaluation>;
  drift(): Promise<Drift[]>;
  audit(): Promise<AuditEntry[]>;
  models(): Promise<Model[]>;
  training(): Promise<TrainingJob[]>;
  infrastructure(): Promise<Infrastructure>;
  csvUrl(robot: string, minutes: number): string | null;
  signIn(password: string): Promise<void>;
  signedIn(): boolean;
  command(robot: string, c: Command): Promise<void>;
  acknowledge(alert: number): Promise<void>;
  createOrder(robot: string, component: string): Promise<void>;
  moveOrder(order: number, step: "start" | "cancel"): Promise<void>;
  setStock(component: string, stock: number, reorderAt: number): Promise<void>;
  promote(model: number): Promise<void>;
  rollback(task: Model["task"]): Promise<void>;
  train(r: TrainingRequest): Promise<void>;
  loadTest(robots: number, seconds: number): Promise<void>;
}
