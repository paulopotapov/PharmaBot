# Security

## What is protected

| Risk | Measure |
|---|---|
| Somebody without permission changes the fleet or the models | Every action needs an operator session: a signed token that expires, issued against `OPERATOR_PASSWORD`. Failed logins are limited to 5 per minute and client. Every action is written to an audit log. |
| A robot impersonates the platform or another service | The broker rejects anonymous clients. The robot account can only publish telemetry and read commands; the platform account has the opposite rights. |
| Malformed or hostile messages | Ingest checks every message against the contract, refuses invalid ones and samples from the future, and treats physically impossible readings as missing. The API validates every request body. All values reach SQL as parameters. |
| Script injection in the interface | Strict Content-Security-Policy, no third-party scripts, fonts or trackers |
| A container is compromised | Non-root users, read-only file systems, no Linux capabilities, no privilege escalation |
| Movement inside the cluster | Network policies deny everything that is not listed. Only the API has a Kubernetes token, and it can only list autoscalers. |
| Leaked credentials | `make env` creates random passwords. The file is ignored by Git and by the image builds. |
| Vulnerable or swapped dependencies | CI runs `pip-audit` on the pinned Python packages and `npm audit` on the frontend. Base images are pinned by digest. |
| Harm to a physical robot | Adapters only read. No code in this repository can move, stop or configure a real robot. |

## Not included

These are needed before exposing the platform outside one machine:

- **TLS.** Compose publishes only on `127.0.0.1`. The [Google Cloud installation](google-cloud.md) puts HTTPS in front of the interface; elsewhere, add a reverse proxy with a certificate. Enable TLS on the broker for real robots.
- **One identity per robot.** All simulated robots share one broker account. Real robots need their own certificate each.
- **Personal accounts.** There is one operator role with one password, so the audit log says what was done but not by whom. Use the organisation's single sign-on if several people operate the fleet.
- **Encrypted storage and backups** for the database.
- **Limits per replica.** The login limit is counted by each API replica on its own.
- **Proof that the network policies hold.** They only work with a network plugin that enforces them. The local test cluster ran on a kernel without that support and let every connection through. Google Kubernetes Engine is set up with Dataplane V2, which enforces them, but was never run. Test it on your cluster: the simulator must not reach the database.
- **Access control for Grafana, Prometheus and Jaeger.** They have none, which is why they only listen on the local machine and inside the cluster.

Models are stored as ONNX and JSON, and the simulator saves its state as a NumPy archive with pickling turned off. Nothing the platform loads can contain executable Python.
