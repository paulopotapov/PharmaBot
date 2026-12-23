"""Reads autoscaler state from the Kubernetes API when the backend runs inside a cluster."""

from __future__ import annotations

import os
import ssl
from pathlib import Path

import httpx

ACCOUNT = Path("/var/run/secrets/kubernetes.io/serviceaccount")


async def autoscalers() -> list[dict] | None:
    """None outside Kubernetes, so the interface can say that nothing is autoscaling."""
    host = os.environ.get("KUBERNETES_SERVICE_HOST")
    if not host or not ACCOUNT.exists():
        return None
    namespace = (ACCOUNT / "namespace").read_text()
    url = (
        f"https://{host}:{os.environ.get('KUBERNETES_SERVICE_PORT', '443')}"
        f"/apis/autoscaling/v2/namespaces/{namespace}/horizontalpodautoscalers"
    )
    try:
        ctx = ssl.create_default_context(cafile=str(ACCOUNT / "ca.crt"))
        async with httpx.AsyncClient(verify=ctx, timeout=3, trust_env=False) as client:
            r = await client.get(
                url, headers={"Authorization": f"Bearer {(ACCOUNT / 'token').read_text()}"}
            )
            r.raise_for_status()
    except (httpx.HTTPError, OSError):
        return []
    out = []
    for h in r.json()["items"]:
        spec, status = h["spec"], h.get("status", {})
        now = [
            m["resource"]["current"].get("averageUtilization")
            for m in status.get("currentMetrics") or []
            if m.get("resource")
        ]
        out.append(
            {
                "service": spec["scaleTargetRef"]["name"],
                "min": spec.get("minReplicas", 1),
                "max": spec["maxReplicas"],
                "current": status.get("currentReplicas", 0),
                "desired": status.get("desiredReplicas", 0),
                "cpu_pct": now[0] if now else None,
                "cpu_target_pct": spec["metrics"][0]["resource"]["target"]["averageUtilization"],
            }
        )
    return out
