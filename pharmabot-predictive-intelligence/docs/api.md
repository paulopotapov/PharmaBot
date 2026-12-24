# API

The complete description is generated from the code with `make docs`: [`openapi.json`](openapi.json).

Base address: `http://localhost:8080/api`. Answers are JSON. Times are ISO 8601 with a time zone.

## Signing in

Reading is open. Everything that changes something needs an operator session.

```sh
TOKEN=$(curl -s localhost:8080/api/session -H 'Content-Type: application/json' \
  -d "{\"password\": \"$OPERATOR_PASSWORD\"}" | jq -r .token)
curl -X POST localhost:8080/api/work-orders -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' -d '{"robot_id": "PB-03", "component": "battery"}'
```

Five wrong passwords per minute and address are allowed. A session lasts 12 hours.

## Read

| Path | Returns |
|---|---|
| `GET /spec` | Channels, components and faults: everything a client needs to label data |
| `GET /fleet` | Every robot with the current estimate per component, and open alerts |
| `GET /stream` | The same as server-sent events, whenever something changes |
| `GET /robots/{id}/telemetry?minutes=` | Readings and anomaly score; `format=csv` for a file |
| `GET /robots/{id}/predictions/{component}?minutes=` | Past estimates next to the hidden wear of the simulator |
| `GET /robots/{id}/timeline?minutes=` | State of all components over time, with failures and replacements |
| `GET /robots/{id}/explanations` | Which readings took life away from each part at risk |
| `GET /alerts`, `GET /events` | Newest first, `limit` up to 500 |
| `GET /quality?minutes=` | Missing hours, missing readings and impossible values per robot |
| `GET /drift` | Distance of live data from the training data, per channel |
| `GET /work-orders`, `GET /spare-parts` | Maintenance state |
| `GET /maintenance/plan` | Best shift for each part at risk. Parameters: `technicians`, `min_on_duty`, `downtime_cost_h`, `failure_stop_h`, `part_cost` |
| `GET /models`, `GET /training`, `GET /evaluation` | Models with their metrics, training jobs, benchmark results |
| `GET /infrastructure` | Replicas, load, delay and database size |

## Change (operator)

| Path | Body |
|---|---|
| `POST /robots/{id}/commands` | `{"type": "replace", "component"}`, `{"type": "fault", "fault"}` or `{"type": "workload", "value"}`. These reach the **simulator**; no adapter for real robots listens to them. |
| `POST /alerts/{id}/ack` | |
| `POST /work-orders` | `{"robot_id", "component", "kind"}` |
| `POST /work-orders/{id}/start`, `/cancel` | Starting needs a part in stock. The order closes when the robot reports the new part. |
| `PUT /spare-parts/{component}` | `{"stock", "reorder_at"}` |
| `POST /models/{id}/promote`, `POST /models/{task}/rollback` | |
| `POST /training` | `{"model", "robots", "epochs"}` |
| `POST /load-test` | `{"robots", "seconds"}` |
| `GET /audit` | Every action above, newest first |

Errors have the form `{"detail": "..."}`: 401 without a session, 404 for something unknown, 409 when the state does not allow it, 422 for invalid input, 429 after too many logins.
