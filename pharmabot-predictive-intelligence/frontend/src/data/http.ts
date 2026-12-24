import type { DataSource, Fleet } from "./types";

const TOKEN = "pharmabot-session";

export class ApiError extends Error {
  constructor(readonly status: number, message: string) {
    super(message);
  }
}

async function request<T>(path: string, body?: unknown, method = "POST"): Promise<T> {
  const headers: Record<string, string> = {};
  const token = sessionStorage.getItem(TOKEN);
  if (body !== undefined) headers["Content-Type"] = "application/json";
  if (token) headers.Authorization = `Bearer ${token}`;
  const r = await fetch(`/api${path}`, {
    method: body === undefined ? "GET" : method,
    headers,
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!r.ok) {
    if (r.status === 401) sessionStorage.removeItem(TOKEN);
    const detail = await r.json().then((j) => j.detail, () => null);
    throw new ApiError(r.status, typeof detail === "string" ? detail : `Request failed (${r.status})`);
  }
  return r.json();
}

export const httpSource: DataSource = {
  live: true,
  spec: () => request("/spec"),
  watchFleet(onData, onStatus) {
    const stream = new EventSource("/api/stream");
    stream.onopen = () => onStatus(true);
    stream.onerror = () => onStatus(false); // the browser reconnects by itself
    stream.onmessage = (e) => onData(JSON.parse(e.data) as Fleet);
    return () => stream.close();
  },
  telemetry: (robot, minutes) => request(`/robots/${robot}/telemetry?minutes=${minutes}`),
  predictions: (robot, component, minutes) =>
    request(`/robots/${robot}/predictions/${component}?minutes=${minutes}`),
  alerts: () => request("/alerts?limit=100"),
  events: () => request("/events?limit=100"),
  timeline: (robot, minutes) => request(`/robots/${robot}/timeline?minutes=${minutes}`),
  explanations: (robot) => request(`/robots/${robot}/explanations`),
  quality: (minutes) => request(`/quality?minutes=${minutes}`),
  workOrders: () => request("/work-orders?limit=60"),
  spareParts: () => request("/spare-parts"),
  plan: (rules) => request(`/maintenance/plan?${new URLSearchParams(
    Object.entries(rules).map(([k, v]) => [k, String(v)]))}`),
  evaluation: () => request("/evaluation"),
  drift: () => request("/drift"),
  audit: () => request("/audit?limit=40"),
  models: () => request("/models"),
  training: () => request("/training"),
  infrastructure: () => request("/infrastructure"),
  csvUrl: (robot, minutes) => `/api/robots/${robot}/telemetry?minutes=${minutes}&format=csv`,
  async signIn(password) {
    const { token } = await request<{ token: string }>("/session", { password });
    sessionStorage.setItem(TOKEN, token);
  },
  signedIn: () => sessionStorage.getItem(TOKEN) !== null,
  command: (robot, c) => request(`/robots/${robot}/commands`, c),
  acknowledge: (alert) => request(`/alerts/${alert}/ack`, {}),
  createOrder: (robot_id, component) => request("/work-orders", { robot_id, component }),
  moveOrder: (order, step) => request(`/work-orders/${order}/${step}`, {}),
  setStock: (component, stock, reorder_at) =>
    request(`/spare-parts/${component}`, { stock, reorder_at }, "PUT"),
  promote: (model) => request(`/models/${model}/promote`, {}),
  rollback: (task) => request(`/models/${task}/rollback`, {}),
  train: (r) => request("/training", r),
  loadTest: (robots, seconds) => request("/load-test", { robots, seconds }),
};
