"""Prometheus metrics of the inference service.

The service does not send metrics anywhere. It keeps counters in memory and
shows their current values as text on /metrics; Prometheus fetches that page
every few seconds (it "scrapes" the pod) and stores what it reads.

One process runs per pod, so the counters of a pod are the counters of this
process. They start at zero when the process starts.
"""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

# Upper bounds, in seconds, of the buckets request durations are counted in.
# A histogram does not store each duration: it counts how many requests took
# at most 5 ms, at most 10 ms, and so on, and Prometheus estimates percentiles
# from these counts. The bounds are dense where this service usually answers
# (10 to 100 ms, depending on the route and the length of the text) and reach
# up to 10 s, so that a slow pod is still told apart from a very slow one.
DURATION_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)

# Probes and scrapes arrive every few seconds whether or not there are users.
# Counting them would hide the real traffic in the request metrics.
UNMEASURED_PATHS = frozenset({"/healthz", "/readyz", "/metrics"})


class ServiceMetrics:
    """The metrics of one application, in a registry of their own.

    A registry per application (and not the global one of the library) lets
    tests build several applications in one process.
    """

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        # Rate and errors: how many requests, by route and HTTP status.
        # Prometheus turns the growing number into "requests per second".
        #
        # The label is "route" and not "endpoint": Prometheus in Kubernetes
        # puts labels of its own on everything it scrapes (namespace, service,
        # pod, container, endpoint, job, instance), and "endpoint" there is
        # the name of the Service port. A metric that uses one of those names
        # loses it: its own label is renamed to "exported_endpoint".
        self.requests = Counter(
            "embedding_service_requests",
            "Requests answered, by route and HTTP status.",
            ["route", "status"],
            registry=self.registry,
        )
        # Duration: from the arrival of a request to its answer, including
        # the time it waited for the model to be free.
        self.duration = Histogram(
            "embedding_service_request_duration_seconds",
            "Time from the arrival of a request to its answer.",
            ["route"],
            buckets=DURATION_BUCKETS,
            registry=self.registry,
        )
        # Saturation: requests in the process right now, running or waiting.
        # One model call runs at a time, so a value above 1 means a queue.
        self.in_progress = Gauge(
            "embedding_service_requests_in_progress",
            "Requests that have arrived and are not answered yet.",
            registry=self.registry,
        )
        # Connections this process asked its callers to close because they
        # had been open long enough (see connections.py). Zero for a long
        # time means callers never keep a connection that long, or the
        # setting is off.
        self.connections_closed = Counter(
            "embedding_service_connections_closed",
            'Answers sent with "Connection: close" to end an old connection.',
            registry=self.registry,
        )
        # Always 1; the information is in the labels. It lets a dashboard
        # show which model version each pod serves.
        self.model_info = Gauge(
            "embedding_service_model_info",
            "The models this process loaded at startup (the value is always 1).",
            ["classifier_version", "embedding_model_revision", "catalog_run_id"],
            registry=self.registry,
        )
