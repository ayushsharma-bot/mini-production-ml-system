"""In-process service telemetry exposed at /metrics (Prometheus text format).

Tracks request counts by route/status, scoring-path counts (fallback usage),
rolling latency percentiles and the rolling alert rate / mean score - the
live signals the monitoring blueprint alerts on.
"""
from __future__ import annotations

import threading
from collections import Counter, deque

import numpy as np


class Telemetry:
    def __init__(self, window: int = 10_000):
        self._lock = threading.Lock()
        self.requests: Counter = Counter()
        self.paths: Counter = Counter()
        self.latency_ms: deque = deque(maxlen=window)
        self.scores: deque = deque(maxlen=window)
        self.flags: deque = deque(maxlen=window)

    def record_request(self, route: str, status: int, latency_ms: float) -> None:
        with self._lock:
            self.requests[(route, status)] += 1
            if route.startswith("/predict"):
                self.latency_ms.append(latency_ms)

    def record_scores(self, proba, flagged, paths) -> None:
        with self._lock:
            self.scores.extend(float(p) for p in proba)
            self.flags.extend(bool(f) for f in flagged)
            self.paths.update(str(p) for p in paths)

    def snapshot(self) -> dict:
        with self._lock:
            lat = np.asarray(self.latency_ms) if self.latency_ms else np.zeros(1)
            total = sum(self.requests.values())
            errors = sum(v for (_, s), v in self.requests.items() if s >= 500)
            return {
                "requests_total": total,
                "server_error_rate": errors / total if total else 0.0,
                "latency_ms_p50": float(np.percentile(lat, 50)),
                "latency_ms_p95": float(np.percentile(lat, 95)),
                "latency_ms_p99": float(np.percentile(lat, 99)),
                "rolling_alert_rate": float(np.mean(self.flags)) if self.flags else 0.0,
                "rolling_mean_score": float(np.mean(self.scores)) if self.scores else 0.0,
                "scoring_path_counts": dict(self.paths),
            }

    def prometheus(self) -> str:
        snap = self.snapshot()
        lines = ["# TYPE fraud_requests_total counter"]
        with self._lock:
            for (route, status), v in sorted(self.requests.items()):
                lines.append(f'fraud_requests_total{{route="{route}",status="{status}"}} {v}')
            lines.append("# TYPE fraud_scoring_path_total counter")
            for path, v in sorted(self.paths.items()):
                lines.append(f'fraud_scoring_path_total{{path="{path}"}} {v}')
        lines.append("# TYPE fraud_latency_ms gauge")
        for q in ("p50", "p95", "p99"):
            lines.append(f'fraud_latency_ms{{quantile="{q}"}} {snap[f"latency_ms_{q}"]:.3f}')
        lines.append(f"fraud_rolling_alert_rate {snap['rolling_alert_rate']:.6f}")
        lines.append(f"fraud_rolling_mean_score {snap['rolling_mean_score']:.6f}")
        lines.append(f"fraud_server_error_rate {snap['server_error_rate']:.6f}")
        return "\n".join(lines) + "\n"
