"""Metrics and traces. Both are off unless configured, so the platform runs without them."""

from __future__ import annotations

import logging

from prometheus_client import start_http_server

from .settings import settings

log = logging.getLogger("observability")


def serve_metrics() -> None:
    """Workers have no web server of their own, so they open a port only for Prometheus."""
    if port := settings().metrics_port:
        start_http_server(port)
        log.info("metrics on port %d", port)


def start_tracing(service: str) -> bool:
    """Sends spans of HTTP requests and SQL statements to an OpenTelemetry collector.

    Statements are recorded without their parameters.
    """
    endpoint = settings().otlp_endpoint
    if not endpoint:
        return False
    from opentelemetry import trace
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.instrumentation.psycopg import PsycopgInstrumentor
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(resource=Resource.create({"service.name": f"pharmabot-{service}"}))
    exporter = OTLPSpanExporter(endpoint=f"{endpoint.rstrip('/')}/v1/traces")
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    PsycopgInstrumentor().instrument()
    log.info("tracing to %s", endpoint)
    return True
