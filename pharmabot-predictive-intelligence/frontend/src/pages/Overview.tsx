import { useApp } from "../context";
import { ago, hours, percent, worstLevel } from "../lib";
import { FleetView } from "../twin/FleetView";
import { Panel, Status, levelMark, levelText } from "../ui";

export function Overview() {
  const { fleet, spec, open, act, source } = useApp();
  const due = fleet.robots.filter((r) => worstLevel(r) === "critical").length;
  const soon = fleet.robots.filter((r) => worstLevel(r) === "warning").length;
  const total = fleet.robots.length;
  const headline = due
    ? `${due} of ${total} robots ${due === 1 ? "is" : "are"} likely to fail within 7 days`
    : soon ? `No failure expected within 7 days, ${soon} ${soon === 1 ? "robot needs" : "robots need"} service soon`
      : "The whole fleet is healthy";
  return (
    <>
      <div className="hero">
        <FleetView robots={fleet.robots} onOpen={(id) => open("twin", id, null)} />
        <div className="hero-text"><h1>{headline}</h1><p>Select a robot to open its digital twin.</p></div>
      </div>
      <div className="page grid overview">
        <Panel title="Remaining life by component">
          <div className="scroll">
            <table className="matrix">
              <thead><tr><th scope="col">Robot</th>{spec.components.map((c) => <th scope="col" key={c.key}>{c.label}</th>)}</tr></thead>
              <tbody>
                {fleet.robots.map((r) => (
                  <tr key={r.id}>
                    <th scope="row">
                      <button className="link" onClick={() => open("twin", r.id, null)}>{r.id}</button>
                      <Status mark={levelMark(worstLevel(r), r.in_service)}>{levelText(worstLevel(r), r.in_service)}</Status>
                    </th>
                    {spec.components.map((c) => {
                      const s = r.components[c.key];
                      return (
                        <td key={c.key}>
                          {s ? (
                            <button className={`cell ${s.level ?? "good"}`} onClick={() => open("twin", r.id, c.key)}
                              title={`${c.label}: ${percent(s.risk)} risk of failure within 7 days`}>
                              <span>{hours(s.rul_h).replace(" left", "")}</span>
                              <i style={{ width: `${Math.max(3, (s.rul_h / 720) * 100)}%` }} />
                            </button>
                          ) : "–"}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>
        <Panel title="Open alerts" aside={<span className="count">{fleet.alerts.length}</span>}>
          {fleet.alerts.length === 0 && <p className="empty">Nothing needs attention right now.</p>}
          <ul className="alerts">
            {fleet.alerts.map((a) => (
              <li key={a.id} className={a.acked_at ? "seen" : ""}>
                <div>
                  <Status mark={a.severity}>{a.robot_id}</Status>
                  <p>{a.message}</p>
                  <small>{ago(a.opened_at)}{a.acked_at && ", acknowledged"}</small>
                </div>
                <span className="actions">
                  <button className="quiet" onClick={() => open("twin", a.robot_id, a.component)}>Inspect</button>
                  {!a.acked_at && source.live && (
                    <button className="quiet" onClick={() => act(() => source.acknowledge(a.id), "Alert acknowledged")}>Acknowledge</button>
                  )}
                </span>
              </li>
            ))}
          </ul>
        </Panel>
      </div>
    </>
  );
}
