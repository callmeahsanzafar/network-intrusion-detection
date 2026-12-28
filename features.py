"""Feature extraction: raw flow dicts -> numeric feature matrix.

Only simple, explainable transformations are used: log1p for heavy-tailed
counts, and ratios for flag behaviour. The destination port itself is not
fed to the model as a raw number (port 443 is not "more" than port 80);
instead a coarse "well-known service port" flag is used.
"""

from __future__ import annotations

import numpy as np

FEATURE_NAMES = [
    "log_duration_s",
    "log_packet_count",
    "log_total_bytes",
    "packets_per_sec_log",
    "bytes_per_packet_log",
    "syn_ratio",
    "ack_ratio",
    "rst_ratio",
    "log_unique_dst_ports",
    "log_unique_dst_ips",
    "log_failed_logins",
    "log_mean_iat_ms",
    "is_well_known_port",
    "failed_logins_per_min_log",
]

_WELL_KNOWN = {21, 22, 23, 25, 53, 80, 123, 143, 443, 993, 1433, 3306, 3389, 8080}


def extract_one(flow: dict) -> list[float]:
    duration = max(float(flow["duration_s"]), 1e-4)
    packets = max(float(flow["packet_count"]), 1.0)
    total_bytes = max(float(flow["total_bytes"]), 1.0)
    return [
        float(np.log1p(duration)),
        float(np.log1p(packets)),
        float(np.log1p(total_bytes)),
        float(np.log1p(packets / duration)),
        float(np.log1p(total_bytes / packets)),
        float(flow["syn_count"]) / packets,
        float(flow["ack_count"]) / packets,
        float(flow["rst_count"]) / packets,
        float(np.log1p(float(flow["unique_dst_ports"]))),
        float(np.log1p(float(flow["unique_dst_ips"]))),
        float(np.log1p(float(flow["failed_logins"]))),
        float(np.log1p(float(flow["mean_iat_ms"]))),
        1.0 if int(flow["dst_port"]) in _WELL_KNOWN else 0.0,
        float(np.log1p(float(flow["failed_logins"]) / (duration / 60.0))),
    ]


def extract(rows: list[dict]) -> np.ndarray:
    """Return an (n_samples, n_features) float array."""
    return np.array([extract_one(r) for r in rows], dtype=float)


class Standardizer:
    """Z-score scaling fitted on the training split only.

    Fitting the scaler on all data (including the test split) would leak
    test-set information into training and inflate the metrics, so `fit`
    must be called with training features only.
    """

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "Standardizer":
        self.mean_ = X.mean(axis=0)
        scale = X.std(axis=0)
        scale[scale == 0.0] = 1.0  # constant feature: leave unscaled
        self.scale_ = scale
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Standardizer.transform called before fit")
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)
