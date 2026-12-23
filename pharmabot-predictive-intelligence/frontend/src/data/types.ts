export type Level = "critical" | "warning" | null;

export interface Channel { key: string; label: string; unit: string; group: string }
export interface Component {
  key: string; label: string; mean_life_h: number; channels: string[]; service_action: string;
}
export interface Spec {
  channels: Channel[]; components: Component[];
  faults: { key: string; label: string; component: string }[];
  step_seconds: number; mlflow_url: string | null;
}
export interface ComponentState {
  time: string; rul_h: number; rul_low_h: number; rul_high_h: number;
  risk: number; age_h: number; level: Level;
}
export interface Robot {
  id: string; last_telemetry: string; hour: number; in_service: boolean; battery_soc: number;
  payload_kg: number; speed_mps: number; anomaly_score: number | null;
  anomaly_channel: string | null; components: Record<string, ComponentState>;
}
export interface Alert {
  id: number; robot_id: string; component: string; kind: "wear" | "anomaly" | "failure";
  severity: "warning" | "critical"; message: string;
  opened_at: string; acked_at: string | null; resolved_at: string | null;
}
export interface Fleet { robots: Robot[]; alerts: Alert[] }
export interface Telemetry {
  time: string[]; hour: number[]; channels: Record<string, number[]>;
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
export interface PrognosisMetrics {
  mae_h: number; mae_last30d_h: number; rmse_last30d_h: number; risk_pr_auc: number;
  risk_roc_auc: number; interval_coverage?: number;
  per_component_mae_last30d_h: Record<string, number>; scatter?: [number, number, number][];
}
export interface AnomalyMetrics {
  roc_auc: number; pr_auc: number; recall: number; false_alarm_rate: number;
  recall_by_fault: Record<string, number>;
}
export interface Model {
  id: number; task: "prognosis" | "anomaly"; name: string;
  stage: "champion" | "candidate" | "archived" | "baseline";
  metrics: { test: PrognosisMetrics & AnomalyMetrics; shared_eval?: PrognosisMetrics };
  curve: Record<string, number>[];
  meta: {
    parameters?: number; train_seconds?: number;
    gate?: { passed: boolean; reason: string }; config?: { robots: number; epochs: number };
  };
  mlflow_run_id: string | null; created_at: string;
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
  models(): Promise<Model[]>;
  training(): Promise<TrainingJob[]>;
  infrastructure(): Promise<Infrastructure>;
  csvUrl(robot: string, minutes: number): string | null;
  signIn(password: string): Promise<void>;
  signedIn(): boolean;
  command(robot: string, c: Command): Promise<void>;
  acknowledge(alert: number): Promise<void>;
  promote(model: number): Promise<void>;
  train(r: TrainingRequest): Promise<void>;
  loadTest(robots: number, seconds: number): Promise<void>;
}
