# Security

## What is protected

| Risk | Measure |
|---|---|
| Somebody without permission changes the fleet or the models | Every action needs an operator session: a signed token that expires, issued against `OPERATOR_PASSWORD`. Failed logins are limited to 5 per minute and client. |
| A robot impersonates the platform or another service | The broker rejects anonymous clients. The robot account can only publish telemetry and read commands; the platform account has the opposite rights. |
| Malformed or hostile messages | Ingest validates every message and drops invalid ones. The API validates every request body. All values reach SQL as parameters. |
| Script injection in the interface | Strict Content-Security-Policy, no third-party scripts, fonts or trackers |
| A container is compromised | Non-root users, read-only file systems, no Linux capabilities, no privilege escalation |
| Movement inside the cluster | Network policies deny everything that is not listed. Only the API has a Kubernetes token, and it can only list autoscalers. |
| Leaked credentials | `make env` creates random passwords. The file is ignored by Git and by the image builds. |
| Vulnerable dependencies | CI runs `pip-audit` on the pinned Python packages and `npm audit` on the frontend |

## Not included

These are needed before exposing the platform outside one machine:

- **TLS.** Compose publishes only on `127.0.0.1`. The [Google Cloud installation](google-cloud.md) puts HTTPS in front of the interface; elsewhere, add a reverse proxy with a certificate. Enable TLS on the broker for real robots.
- **One identity per robot.** All simulated robots share one broker account. Real robots need their own certificate each.
- **Personal accounts.** There is one operator role with one password. Use the organisation's single sign-on if several people operate the fleet.
- **Encrypted storage and backups** for the database.

Models are stored as ONNX, which holds a computation graph and not executable Python. Pickle files are used only locally: `make train` keeps intermediate results in `machine-learning/build`, and the simulator keeps its own state. Never load one from somebody else.
