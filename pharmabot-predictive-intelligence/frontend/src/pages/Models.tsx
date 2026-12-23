import { type FormEvent, useState } from "react";
import { LineChart } from "../charts/LineChart";
import { Scatter } from "../charts/Scatter";
import { useApp } from "../context";
import type { Model } from "../data/types";
import { compact, percent, usePoll } from "../lib";
import { Panel, Status } from "../ui";

const NAME: Record<string, string> = {
  ensemble: "Three networks averaged", hybrid: "Networks and boosting averaged", lstm: "LSTM", lstm_physics: "LSTM with physics loss", transformer: "Time-series Transformer",
  autoencoder: "Autoencoder", age: "Fixed schedule by age", ridge: "Linear regression",
  gbm: "Gradient boosting", pca: "PCA", zscore: "Z-score",
};
const STAGE = { champion: "In production", candidate: "Ready to promote", archived: "Not in use", baseline: "Comparison only" };

export function Models() {
  const { source, spec, act } = useApp();
  const models = usePoll(() => source.models(), 5000, []);
  const jobs = usePoll(() => source.training(), 2000, []);
  const [curveOf, setCurveOf] = useState<number | null>(null);
  if (!models.data) return <p className="boot">{models.error ?? "Loading models"}</p>;
  const prognosis = models.data.filter((m) => m.task === "prognosis");
  const anomaly = models.data.filter((m) => m.task === "anomaly");
  // trained from the interface: smaller fleets, so listed apart from the reference comparison
  const reference = prognosis.filter((m) => !m.metrics.shared_eval).sort((a, b) => a.metrics.test.mae_last30d_h - b.metrics.test.mae_last30d_h);
  const refAnomaly = anomaly.filter((m) => !m.meta.gate).sort((a, b) => b.metrics.test.pr_auc - a.metrics.test.pr_auc);
  const trained = models.data.filter((m) => m.meta.gate).reverse();
  const champion = prognosis.find((m) => m.stage === "champion");
  const best = reference[0];
  const worst = Math.max(...reference.map((m) => m.metrics.test.mae_last30d_h));
  const age = reference.find((m) => m.name === "age");
  const curved = models.data.find((m) => m.id === curveOf) ?? prognosis.find((m) => m.curve.length);
  const promote = (m: Model) => m.stage !== "champion" && m.stage !== "baseline" && m.meta.gate?.passed !== false && source.live && (
    <button className="quiet" onClick={() => act(async () => { await source.promote(m.id); models.reload(); }, `${NAME[m.name]} is now in production`)}>Put in production</button>
  );
  return (
    <div className="page">
      <h1>AI models</h1>
      <Panel title="Remaining life: average error on robots never seen in training">
        {champion && age && best && (
          <p className="lead">
            {NAME[champion.name]} is in production and is off by {Math.round(champion.metrics.test.mae_last30d_h)} hours on average in a component's last 30 days, against {Math.round(age.metrics.test.mae_last30d_h)} hours for a fixed schedule.
            {best.id !== champion.id && ` ${NAME[best.name]} alone reaches ${Math.round(best.metrics.test.mae_last30d_h)} hours.`}
          </p>
        )}
        <div className="scroll">
          <table className="models">
            <thead><tr><th scope="col">Model</th><th scope="col" className="wide">Error in the last 30 days</th><th scope="col">Finds failures due in 7 days <small>PR-AUC</small></th><th scope="col">80% range holds</th><th scope="col">Size</th><th scope="col">Status</th><th /></tr></thead>
            <tbody>
              {reference.map((m) => (
                <tr key={m.id} className={m.stage}>
                  <th scope="row">{NAME[m.name] ?? m.name}</th>
                  <td><div className="bar"><i style={{ width: `${(78 * m.metrics.test.mae_last30d_h) / worst}%` }} /><span>{m.metrics.test.mae_last30d_h.toFixed(0)} h</span></div></td>
                  <td className="num">{m.metrics.test.risk_pr_auc.toFixed(3)}</td>
                  <td className="num">{m.metrics.test.interval_coverage ? percent(m.metrics.test.interval_coverage) : "–"}</td>
                  <td className="num">{m.meta.parameters ? compact(m.meta.parameters) : "–"}</td>
                  <td className="nowrap">{STAGE[m.stage]}</td>
                  <td>{promote(m)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>
      <div className="grid halves">
        <Panel title={champion ? `${NAME[champion.name]}, in production` : "Production model"}>
          {champion?.metrics.test.scatter && <Scatter points={champion.metrics.test.scatter} components={spec.components} color="var(--s1)" />}
          <p className="hint">The dashed diagonal is a perfect prediction. {champion?.metrics.test.scatter?.length} random test samples from the last 30 days of life.</p>
        </Panel>
        <Panel title="Training curve" aside={
          <label className="field inline">Model
            <select value={curved?.id ?? ""} onChange={(e) => setCurveOf(Number(e.target.value))}>
              {models.data.filter((m) => m.curve.length).map((m) => <option key={m.id} value={m.id}>{NAME[m.name]} #{m.id}</option>)}
            </select>
          </label>}>
          {curved && (curved.task === "prognosis" ? (
            <LineChart title="Validation error in the last 30 days" unit="h" x={curved.curve.map((p) => p.epoch)} height={300}
              xTick={String} xSteps={[1, 2, 5, 10]} xLabel={(v) => `Epoch ${v}`} domain={[0, null]}
              series={[{ key: "v", label: "Validation", color: "var(--s1)", values: curved.curve.map((p) => p.val_mae_last30d_h) }]} />
          ) : (
            <LineChart title="Reconstruction error" unit="" x={curved.curve.map((p) => p.epoch)} height={300} domain={[0, null]}
              xTick={String} xSteps={[1, 2, 5, 10]} xLabel={(v) => `Epoch ${v}`}
              series={[{ key: "t", label: "Training", color: "var(--s2)", values: curved.curve.map((p) => p.train_loss) },
                { key: "v", label: "Validation", color: "var(--s1)", values: curved.curve.map((p) => p.val_loss) }]} />
          ))}
        </Panel>
      </div>
      <Panel title="Anomaly detection: faults found in robots never seen in training">
        <div className="scroll">
          <table className="models">
            <thead><tr><th scope="col">Method</th><th scope="col">PR-AUC</th><th scope="col">Faulty hours found</th><th scope="col">False alarms</th>
              {spec.faults.map((f) => <th scope="col" key={f.key}>{f.label}</th>)}<th scope="col">Status</th></tr></thead>
            <tbody>
              {refAnomaly.map((m) => (
                <tr key={m.id} className={m.stage}>
                  <th scope="row">{NAME[m.name] ?? m.name}</th>
                  <td className="num">{m.metrics.test.pr_auc.toFixed(3)}</td><td className="num">{percent(m.metrics.test.recall)}</td>
                  <td className="num">{percent(m.metrics.test.false_alarm_rate, 1)}</td>
                  {spec.faults.map((f) => <td className="num" key={f.key}>{percent(m.metrics.test.recall_by_fault[f.key])}</td>)}
                  <td className="nowrap">{STAGE[m.stage]}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>
      <div className="grid halves">
        <Panel title="Train a new model">
          {source.live ? <TrainForm onTrain={(r) => act(async () => { await source.train(r); jobs.reload(); }, "Training job queued")} />
            : <p className="empty">Training runs on the platform itself. This page is a recording.</p>}
          <p className="hint">A new model is tested against the one in production on the same unseen robots. It is only offered for production if it is at least as good.</p>
          {spec.mlflow_url && <p><a href={spec.mlflow_url} target="_blank" rel="noreferrer">Open the experiments in MLflow</a></p>}
        </Panel>
        <Panel title="Training jobs">
          {jobs.data?.length === 0 && <p className="empty">No jobs yet.</p>}
          <ul className="jobs">
            {jobs.data?.map((j) => {
              const m = trained.find((x) => x.id === j.model_id);
              const done = j.progress.length / j.config.epochs;
              return (
                <li key={j.id}>
                  <b>{NAME[j.config.model]} #{j.model_id ?? `job ${j.id}`}</b>
                  <Status mark={j.status === "failed" ? "critical" : j.status === "succeeded" ? "good" : "repair"}>
                    {{ queued: "Queued", running: `Epoch ${j.progress.length} of ${j.config.epochs}`, succeeded: "Finished", failed: "Failed" }[j.status]}
                  </Status>
                  {j.status === "running" && <progress value={done} max={1} />}
                  {j.message && <p>{j.message}</p>}
                  <span className="actions">
                    {m && <button className="quiet" onClick={() => setCurveOf(m.id)}>Show curve</button>}
                    {m && promote(m)}{m?.stage === "champion" && <Status mark="good">In production</Status>}
                  </span>
                </li>
              );
            })}
          </ul>
        </Panel>
      </div>
    </div>
  );
}

function TrainForm({ onTrain }: { onTrain: (r: { model: string; robots: number; epochs: number }) => void }) {
  const submit = (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const f = new FormData(e.currentTarget);
    onTrain({ model: String(f.get("model")), robots: Number(f.get("robots")), epochs: Number(f.get("epochs")) });
  };
  return (
    <form className="train" onSubmit={submit}>
      <label className="field">Model
        <select name="model">{["lstm", "lstm_physics", "transformer", "autoencoder"].map((m) => <option key={m} value={m}>{NAME[m]}</option>)}</select>
      </label>
      <label className="field">Simulated robots<input name="robots" type="number" min={20} max={400} defaultValue={60} required /></label>
      <label className="field">Epochs<input name="epochs" type="number" min={1} max={40} defaultValue={6} required /></label>
      <button type="submit">Start training</button>
    </form>
  );
}
