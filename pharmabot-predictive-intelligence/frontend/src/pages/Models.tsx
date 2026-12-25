import { type FormEvent, useState } from "react";
import { LineChart } from "../charts/LineChart";
import { Reliability } from "../charts/Reliability";
import { Scatter } from "../charts/Scatter";
import { useApp } from "../context";
import type { Evaluation, Model } from "../data/types";
import { compact, inText, percent, usePoll } from "../lib";
import { Select } from "../Select";
import { Bars, Figure, Panel, Status, Tabs } from "../ui";

const NAME: Record<string, string> = {
  ensemble: "Networks averaged", hybrid: "Networks and boosting averaged", mixture: "GRU and boosting, weighted by component", lstm: "LSTM", lstm_physics: "LSTM with physics loss",
  gru: "GRU", tcn: "Temporal convolutions", transformer: "Time-series Transformer", survival: "Survival network",
  autoencoder: "Autoencoder", age: "Fixed schedule by age", weibull: "Weibull by age", ridge: "Linear regression",
  random_forest: "Random forest", gbm: "Gradient boosting", isolation_forest: "Isolation forest", pca: "PCA", zscore: "Z-score",
};
// models since PPI-1200 also learn from robots of other age, work and temperature
const name = (n: string): string => n.endsWith("_varied") ? `${name(n.replace("_varied", ""))}, varied robots` : NAME[n] ?? n;
const STAGE = { champion: "In production", candidate: "Ready to promote", archived: "Not in use", baseline: "Comparison only" };
const TRAINABLE = ["gbm", "lstm", "lstm_physics", "gru", "tcn", "transformer", "survival", "autoencoder"];

const VIEWS = {
  life: "Remaining life", anomaly: "Anomalies", conditions: "Harder conditions",
  why: "Explanations", speed: "Speed", training: "Training",
};
type View = keyof typeof VIEWS;

interface Shared { models: Model[]; reload: () => void; promote: (m: Model) => React.ReactNode; evaluation: Evaluation | null }

export function Models() {
  const { source, act } = useApp();
  const [view, setView] = useState<View>("life");
  const models = usePoll(() => source.models(), 5000, []);
  const evaluation = usePoll(() => source.evaluation(), 3_600_000, []);
  if (!models.data) return <p className="boot">{models.error ?? "Loading models"}</p>;
  const promote = (m: Model) => m.stage !== "champion" && m.stage !== "baseline" && ((m.meta.gate ?? m.meta.final_evaluation)?.passed || m.promoted_at) && source.live && (
    <button className="quiet" onClick={() => act(async () => { await source.promote(m.id); models.reload(); }, `${name(m.name)} is now in production`)}>Put in production</button>
  );
  const Body = { life: Life, anomaly: Anomaly, conditions: Conditions, why: Why, speed: Speed, training: Training }[view];
  return (
    <div className="page">
      <div className="toolbar"><h1>AI models</h1><Tabs label="Model views" tabs={VIEWS} value={view} onChange={setView} /></div>
      {evaluation.error && view !== "life" && view !== "anomaly" && view !== "training" && <p className="error">{evaluation.error}</p>}
      <Body models={models.data} reload={models.reload} promote={promote} evaluation={evaluation.data} />
    </div>
  );
}

/** Goes back to the model that served before; offered only when there is one. */
function Rollback({ task, models, reload }: { task: Model["task"]; models: Model[]; reload: () => void }) {
  const { source, act } = useApp();
  const before = models.filter((m) => m.task === task && m.stage !== "champion" && m.promoted_at)
    .sort((a, b) => b.promoted_at!.localeCompare(a.promoted_at!))[0];
  if (!before || !source.live) return null;
  return (
    <button className="quiet" onClick={() => act(async () => { await source.rollback(task); reload(); }, `${name(before.name)} is back in production`)}>
      Go back to {name(before.name)}
    </button>
  );
}

// --- remaining life --------------------------------------------------------------------------
function Life({ models, reload, promote }: Shared) {
  const { spec } = useApp();
  const prognosis = models.filter((m) => m.task === "prognosis");
  // trained from the interface: smaller fleets, so listed apart from the reference comparison
  const reference = prognosis.filter((m) => !m.meta.gate).sort((a, b) => a.metrics.test.mae_last30d_h - b.metrics.test.mae_last30d_h);
  const champion = prognosis.find((m) => m.stage === "champion");
  const age = reference.find((m) => m.name === "age");
  const best = reference[0];
  const worst = Math.max(...reference.map((m) => m.metrics.test.mae_last30d_h));
  const t = champion?.metrics.test;
  return (
    <>
      {champion && t && (
        <Panel title={`${name(champion.name)}, in production`} aside={<Rollback task="prognosis" models={models} reload={reload} />}>
          <div className="kpis inset">
            <Figure label="Average error, last 30 days of life" value={`${Math.round(t.mae_last30d_h)} h`} note={t.median_ae_last30d_h ? `Half of the errors are below ${Math.round(t.median_ae_last30d_h)} h` : undefined} />
            {age && <Figure label="Same error, schedule by age" value={`${Math.round(age.metrics.test.mae_last30d_h)} h`} note="What a service calendar would do" />}
            {t.alarms && <Figure label="Failures warned a day ahead" value={percent(t.alarms.warned_a_day_ahead, 1)} note={`${Math.round(t.alarms.median_lead_h)} h ahead at the median, ${t.alarms.failures} test failures`} />}
            {t.alarms && <Figure label="False alarms" value={t.alarms.false_alarms_per_robot_month.toFixed(2)} note="Per robot and month" />}
            <Figure label="80% range holds" value={percent(t.interval_coverage_last30d)} note={`In the last 30 days of life. ${percent(t.interval_coverage)} over all parts`} />
          </div>
        </Panel>
      )}
      <Panel title="All models on robots never seen in training">
        {best && champion && champion.metrics.test.mae_last30d_h - best.metrics.test.mae_last30d_h >= 1 && <p className="lead">{name(best.name)} has the smallest error in this table: {Math.round(best.metrics.test.mae_last30d_h)} h. The production model was chosen on separate validation robots, not on these.</p>}
        <div className="scroll"><table className="models">
          <thead><tr>
            <th scope="col">Model</th><th scope="col" className="wide">Average error, last 30 days</th><th scope="col">RMSE</th>
            <th scope="col">Finds failures due in 7 days <small>PR-AUC</small></th><th scope="col">Risk error <small>Brier</small></th>
            <th scope="col">80% range holds</th><th scope="col">Size</th><th scope="col">Status</th><th />
          </tr></thead>
          <tbody>
            {reference.map((m) => {
              const r = m.metrics.test;
              const s = m.metrics.seeds;
              return (
                <tr key={m.id} className={m.stage}>
                  <th scope="row">{name(m.name)}</th>
                  <td>
                    <div className="bar"><i style={{ width: `${(64 * r.mae_last30d_h) / worst}%` }} /><span>{r.mae_last30d_h.toFixed(0)} h</span>
                      {s && <small title={`Mean and spread of ${s.runs} trainings with different seeds`}>{s.mae_last30d_h[0].toFixed(0)} ± {s.mae_last30d_h[1].toFixed(1)}</small>}</div>
                  </td>
                  <td className="num">{r.rmse_last30d_h?.toFixed(0) ?? "–"}{r.rmse_last30d_h && " h"}</td>
                  <td className="num">{r.risk_pr_auc?.toFixed(3) ?? "–"}</td>
                  <td className="num">{r.brier?.toFixed(3) ?? "–"}</td>
                  <td className="num">{percent(r.interval_coverage_last30d || null)}</td>
                  <td className="num">{m.meta.parameters ? compact(m.meta.parameters) : "–"}</td>
                  <td className="nowrap">{STAGE[m.stage]}</td>
                  <td>{promote(m)}</td>
                </tr>
              );
            })}
          </tbody>
        </table></div>
        <p className="hint">The small number after a bar is the mean and spread over several trainings with different random seeds. All robots are simulated.</p>
      </Panel>
      {t && (
        <div className="grid thirds-grid">
          <Panel title="Accuracy">
            {t.scatter && <Scatter points={t.scatter} components={spec.components} color="var(--s1)" />}
            <p className="hint">The dashed diagonal is a perfect prediction.</p>
          </Panel>
          <Panel title="Can the risk be trusted?">
            {t.reliability && <Reliability points={t.reliability} />}
            <p className="hint">On the diagonal, a risk of 40% means that 4 of 10 such parts really fail in time.</p>
          </Panel>
          <Panel title="Error by component">
            <Bars rows={spec.components.map((c) => ({ key: c.key, label: c.label, value: t.per_component_mae_last30d_h[c.key] ?? 0 })).sort((a, b) => b.value - a.value)}
              format={(v) => `${v.toFixed(0)} h`} />
            <p className="hint">Average error in the last 30 days of life.</p>
          </Panel>
        </div>
      )}
    </>
  );
}

// --- anomalies -------------------------------------------------------------------------------
function Anomaly({ models, reload, promote, evaluation }: Shared) {
  const { spec } = useApp();
  const rows = models.filter((m) => m.task === "anomaly" && !m.meta.gate).sort((a, b) => b.metrics.test.pr_auc - a.metrics.test.pr_auc);
  const known = spec.faults.filter((f) => !f.held_out);
  const unseen = spec.faults.filter((f) => f.held_out);
  const hard = evaluation?.conditions.anomaly.with_unseen_fault;
  return (
    <>
      <Panel title="Faults found in robots never seen in training" aside={<Rollback task="anomaly" models={models} reload={reload} />}>
        <div className="scroll"><table className="models">
          <thead><tr><th scope="col">Method</th><th scope="col">PR-AUC</th><th scope="col">Faulty hours found</th><th scope="col">False alarms</th>
            {known.map((f) => <th scope="col" key={f.key}>{f.label}</th>)}<th scope="col">Status</th><th /></tr></thead>
          <tbody>
            {rows.map((m) => (
              <tr key={m.id} className={m.stage}>
                <th scope="row">{name(m.name)}</th>
                <td className="num">{m.metrics.test.pr_auc.toFixed(3)}</td><td className="num">{percent(m.metrics.test.recall)}</td>
                <td className="num">{percent(m.metrics.test.false_alarm_rate, 1)}</td>
                {known.map((f) => <td className="num" key={f.key}>{percent(m.metrics.test.recall_by_fault[f.key])}</td>)}
                <td className="nowrap">{STAGE[m.stage]}</td><td>{promote(m)}</td>
              </tr>
            ))}
          </tbody>
        </table></div>
        <p className="hint">These methods only learn from healthy robots. The faults are used to test them, never to train them.</p>
      </Panel>
      {hard && unseen.map((f) => (
        <Panel key={f.key} title={`A fault nobody planned for: ${inText(f.label)}`}>
          <p className="lead">The production detector finds {percent(hard.recall_by_fault[f.key])} of the hours with this fault. It was left out of all development, to test how the detector handles surprises.</p>
        </Panel>
      ))}
    </>
  );
}

// --- harder conditions -----------------------------------------------------------------------
function Conditions({ models, evaluation }: Shared) {
  const rows = Object.entries(evaluation?.conditions.prognosis ?? {});
  const champion = models.find((m) => m.task === "prognosis" && m.stage === "champion")?.name;
  const names = [...new Set(rows.flatMap(([, r]) => Object.keys(r.models)))];
  const [picked, setPicked] = useState<string | null>(null);
  const shown = picked ?? (champion && names.includes(champion) ? champion : names[0]);
  if (!rows.length || !shown) return null;
  return (
    <Panel title="What happens when the hospital differs from the training data?"
      aside={<Select inline label="Model" value={shown} onChange={setPicked} options={names.map((n) => ({ value: n, label: name(n) }))} />}>
      <div className="scroll"><table className="models">
        <thead><tr><th scope="col">Fleet</th><th scope="col" className="wide">Average error, last 30 days</th><th scope="col">Bias, last 3 days</th>
          <th scope="col">Finds failures <small>PR-AUC</small></th><th scope="col">80% range holds, last 30 days</th><th scope="col">Warned a day ahead</th><th scope="col">False alarms <small>robot and month</small></th></tr></thead>
        <tbody>
          {rows.map(([k, r]) => {
            const m = r.models[shown];
            const top = Math.max(...rows.map(([, o]) => o.models[shown].mae_last30d_h));
            return (
              <tr key={k}>
                <th scope="row">{r.label}</th>
                <td><div className="bar"><i style={{ width: `${(78 * m.mae_last30d_h) / top}%`, background: "var(--s1)" }} /><span>{m.mae_last30d_h.toFixed(0)} h</span></div></td>
                <td className="num">{m.bias_last72h_h > 0 && "+"}{m.bias_last72h_h.toFixed(0)} h</td><td className="num">{m.risk_pr_auc.toFixed(3)}</td>
                <td className="num">{percent(m.interval_coverage_last30d)}</td><td className="num">{percent(m.alarms.warned_a_day_ahead, 1)}</td>
                <td className="num">{m.alarms.false_alarms_per_robot_month.toFixed(2)}</td>
              </tr>
            );
          })}
        </tbody>
      </table></div>
      <p className="hint">A positive bias means the model promised more life than the part had. None of these fleets was used in training, and the models were not adapted to them.</p>
    </Panel>
  );
}

// --- explanations ----------------------------------------------------------------------------
const GROUPS: Record<string, string> = { age: "Age of the part", operation: "How the robot is used", other: "Readings of other parts" };
function Why({ evaluation }: Shared) {
  const { spec } = useApp();
  const [part, setPart] = useState(spec.components[0].key);
  const e = evaluation?.explanations;
  if (!e) return null;
  const label = (k: string) => GROUPS[k] ?? spec.channels.find((c) => c.key === k)?.label ?? k;
  const rows = (m: Record<string, number>) => Object.entries(m).sort((a, b) => b[1] - a[1]).slice(0, 7).map(([k, v]) => ({ key: k, label: label(k), value: v }));
  return (
    <>
      <Panel title="Do the explanations tell the truth about the model?">
        <div className="kpis inset">
          <Figure label="Life returned by the top input" value={`${Math.round(e.life_returned_by_top_input_h)} h`} note="When it is set back to its healthy value" />
          <Figure label="Life returned by another input" value={`${Math.round(e.life_returned_by_another_input_h)} h`} note="Chosen at random, for comparison" />
          {e.rank_agreement_with_integrated_gradients !== null && <Figure label="Agreement with a second method" value={e.rank_agreement_with_integrated_gradients.toFixed(2)} note="Rank correlation with integrated gradients, 1 is identical" />}
        </div>
        <p className="hint">Measured on {e.windows} worn parts of robots never seen in training. An explanation shows what the model reacts to. It does not prove what caused the wear.</p>
      </Panel>
      <div className="toolbar">
        <Select inline label="Component" value={part} onChange={setPart} options={spec.components.map((c) => ({ value: c.key, label: c.label }))} />
      </div>
      <div className="grid halves">
        <Panel title="What single predictions rest on">
          <Bars rows={rows(e.mean_share[part] ?? {})} format={(v) => percent(v)} />
          <p className="hint">Average Shapley share for parts within two weeks of failure.</p>
        </Panel>
        <Panel title="What the model needs overall">
          <Bars rows={rows(e.permutation_importance_h[part] ?? {})} format={(v) => `${v.toFixed(1)} h`} />
          <p className="hint">Error added when this input is shuffled between robots.</p>
        </Panel>
      </div>
    </>
  );
}

// --- speed -----------------------------------------------------------------------------------
function Speed({ evaluation, models }: Shared) {
  const rows = Object.entries(evaluation?.speed.models ?? {}).sort((a, b) => a[1].latency_ms_p50 - b[1].latency_ms_p50);
  if (!rows.length) return null;
  const serving = new Set(models.filter((m) => m.stage === "champion").map((m) => m.name));
  return (
    <Panel title="Cost of one prediction, on one processor thread">
      <div className="scroll"><table className="models">
        <thead><tr><th scope="col">Model</th><th scope="col">Median time</th><th scope="col">95% are faster than</th><th scope="col">Robots per second, in batches</th><th scope="col">Memory</th><th scope="col">File</th></tr></thead>
        <tbody>
          {rows.map(([k, s]) => (
            <tr key={k} className={serving.has(k) ? "champion" : ""}>
              <th scope="row">{name(k)}</th><td className="num">{s.latency_ms_p50.toFixed(2)} ms</td><td className="num">{s.latency_ms_p95.toFixed(2)} ms</td>
              <td className="num">{compact(s.windows_per_second)}</td><td className="num">{s.memory_mb.toFixed(0)} MB</td><td className="num">{s.file_mb.toFixed(1)} MB</td>
            </tr>
          ))}
        </tbody>
      </table></div>
      <p className="hint">ONNX Runtime without a graphics card. A batch is one call with {evaluation?.speed.batch ?? 256} robots, which is cheaper than asking for each one. Highlighted rows are in production.</p>
    </Panel>
  );
}

// --- training --------------------------------------------------------------------------------
function Training({ models, promote }: Shared) {
  const { source, spec, act } = useApp();
  const jobs = usePoll(() => source.training(), 2000, []);
  const [curveOf, setCurveOf] = useState<number | null>(null);
  const trained = models.filter((m) => m.meta.gate);
  const withCurve = models.filter((m) => m.curve.length);
  const curved = withCurve.find((m) => m.id === curveOf) ?? withCurve[0];
  const epochs = { xTick: String, xSteps: [1, 2, 5, 10], xLabel: (v: number) => `Epoch ${v}`, domain: [0, null] as [number, null], height: 300 };
  return (
    <>
      <div className="grid halves">
        <Panel title="Train a new model">
          {source.live ? <TrainForm onTrain={(r) => act(async () => { await source.train(r); jobs.reload(); }, "Training job queued")} />
            : <p className="empty">Training runs on the platform itself. This page is a recording.</p>}
          <p className="hint">Every new model is tested on new robots that no model has seen, together with the one in production. It is only offered for production if it passes every check.</p>
          {spec.mlflow_url && <p><a href={spec.mlflow_url} target="_blank" rel="noreferrer">Open the experiments in MLflow</a></p>}
        </Panel>
        <Panel title="Training jobs">
          {jobs.data?.length === 0 && <p className="empty">No jobs yet.</p>}
          <ul className="jobs">
            {jobs.data?.map((j) => {
              const m = trained.find((x) => x.id === j.model_id);
              return (
                <li key={j.id}>
                  <b>{name(j.config.model)} #{j.model_id ?? `job ${j.id}`}</b>
                  <Status mark={j.status === "failed" ? "critical" : j.status === "succeeded" ? "good" : "repair"}>
                    {{ queued: "Queued", running: j.config.model === "gbm" ? "Running" : `Epoch ${j.progress.length} of ${j.config.epochs}`, succeeded: "Finished", failed: "Failed" }[j.status]}
                  </Status>
                  {j.status === "running" && j.config.model !== "gbm" && <progress value={j.progress.length / j.config.epochs} max={1} />}
                  {j.message && <p>{j.message}</p>}
                  <span className="actions">
                    {m && m.curve.length > 0 && <button className="quiet" onClick={() => setCurveOf(m.id)}>Show curve</button>}
                    {m && promote(m)}{m?.stage === "champion" && <Status mark="good">In production</Status>}
                  </span>
                </li>
              );
            })}
          </ul>
        </Panel>
      </div>
      {curved && (
        <Panel title="Training curve" aside={
          <Select inline label="Model" value={String(curved.id)} onChange={(v) => setCurveOf(Number(v))}
            options={withCurve.map((m) => ({ value: String(m.id), label: `${name(m.name)} #${m.id}` }))} />}>
          {curved.task === "prognosis" ? (
            <LineChart title="Validation error in the last 30 days" unit="h" x={curved.curve.map((p) => p.epoch)} {...epochs}
              series={[{ key: "v", label: "Validation", color: "var(--s1)", values: curved.curve.map((p) => p.val_mae_last30d_h) }]} />
          ) : (
            <LineChart title="Reconstruction error" unit="" x={curved.curve.map((p) => p.epoch)} {...epochs}
              series={[{ key: "t", label: "Training", color: "var(--s2)", values: curved.curve.map((p) => p.train_loss) },
                { key: "v", label: "Validation", color: "var(--s1)", values: curved.curve.map((p) => p.val_loss) }]} />
          )}
        </Panel>
      )}
    </>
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
      <Select label="Model" name="model" value="gbm" options={TRAINABLE.map((m) => ({ value: m, label: name(m) }))} />
      <label className="field">Simulated robots<input name="robots" type="number" min={20} max={400} defaultValue={60} required /></label>
      <label className="field">Epochs, for networks<input name="epochs" type="number" min={1} max={40} defaultValue={6} required /></label>
      <button type="submit">Start training</button>
    </form>
  );
}
