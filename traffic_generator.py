"""Synthetic, labelled network-flow generator (educational demo only).

IMPORTANT: every record produced here is SYNTHETIC. The numbers are drawn
from hand-chosen statistical distributions that loosely imitate the shape of
four traffic classes. They are not captured traffic, they do not come from
any real network, and a model that scores well on them has NOT been shown to
detect real attacks. See README.md for guidance on real datasets
(CICIDS2017, NSL-KDD) for any serious evaluation.

Classes
-------
normal       : ordinary client/server flows
port_scan    : many destination ports, mostly SYN probes, little data
ddos         : very high packet rate, many sources, small packets
brute_force  : repeated failed login attempts against one service

The distributions deliberately overlap (noise, occasional outliers) so the
classification task is not trivially separable and the reported metrics are
not a meaningless 100%.
"""

from __future__ import annotations

import numpy as np

CLASSES = ["normal", "port_scan", "ddos", "brute_force"]

# Raw flow fields produced for every record.
FLOW_FIELDS = [
    "duration_s",
    "packet_count",
    "total_bytes",
    "syn_count",
    "ack_count",
    "rst_count",
    "unique_dst_ports",
    "unique_dst_ips",
    "failed_logins",
    "mean_iat_ms",
    "dst_port",
]


def _clip(value: float, low: float, high: float) -> float:
    return float(min(max(value, low), high))


def _one_flow(rng: np.random.Generator, label: str) -> dict:
    """Draw one synthetic flow of the given class."""
    if label == "normal":
        duration = _clip(rng.lognormal(mean=0.6, sigma=0.9), 0.05, 120.0)
        packets = int(_clip(rng.lognormal(mean=3.7, sigma=1.25), 4, 30000))
        bytes_per_packet = _clip(rng.normal(650, 320), 60, 1500)
        syn = max(1, int(round(packets * rng.uniform(0.005, 0.04))))
        rst = int(round(packets * rng.uniform(0.0, 0.02)))
        unique_ports = int(_clip(rng.lognormal(mean=0.5, sigma=1.0), 1, 60))
        unique_ips = int(_clip(rng.lognormal(mean=0.4, sigma=1.0), 1, 60))
        failed = int(_clip(rng.poisson(0.5), 0, 25))
        dst_port = int(rng.choice([80, 443, 443, 443, 53, 25, 993, 8080, 8443, 5222, 3478]))
    elif label == "port_scan":
        duration = _clip(rng.lognormal(mean=1.2, sigma=0.8), 0.1, 90.0)
        packets = int(_clip(rng.lognormal(mean=4.4, sigma=1.15), 10, 20000))
        bytes_per_packet = _clip(rng.normal(90, 45), 40, 420)
        syn = int(round(packets * rng.uniform(0.25, 0.98)))
        rst = int(round(packets * rng.uniform(0.05, 0.45)))
        unique_ports = int(_clip(rng.lognormal(mean=3.3, sigma=1.25), 2, 1500))
        unique_ips = int(_clip(rng.lognormal(mean=0.5, sigma=1.0), 1, 40))
        failed = int(rng.poisson(0.05))
        # Scans often probe well-known services, not only random ports.
        dst_port = int(rng.choice([21, 22, 23, 25, 53, 80, 110, 139, 443, 445, 993, 3306, 3389, 8080])) if rng.random() < 0.65 else int(rng.integers(1, 65536))
    elif label == "ddos":
        duration = _clip(rng.lognormal(mean=1.6, sigma=0.7), 0.2, 180.0)
        packets = int(_clip(rng.lognormal(mean=7.3, sigma=1.35), 80, 200000))
        bytes_per_packet = _clip(rng.normal(220, 160), 40, 1200)
        syn = int(round(packets * rng.uniform(0.08, 0.95)))
        rst = int(round(packets * rng.uniform(0.0, 0.15)))
        unique_ports = int(_clip(rng.lognormal(mean=0.7, sigma=1.0), 1, 60))
        unique_ips = int(_clip(rng.lognormal(mean=3.1, sigma=1.3), 1, 3000))
        failed = int(rng.poisson(0.05))
        dst_port = int(rng.choice([80, 443, 53, 123, 8080]))
    elif label == "brute_force":
        duration = _clip(rng.lognormal(mean=2.6, sigma=0.8), 1.0, 600.0)
        packets = int(_clip(rng.lognormal(mean=4.8, sigma=1.1), 15, 30000))
        bytes_per_packet = _clip(rng.normal(260, 130), 60, 900)
        syn = int(round(packets * rng.uniform(0.05, 0.30)))
        rst = int(round(packets * rng.uniform(0.02, 0.20)))
        unique_ports = int(_clip(rng.lognormal(mean=0.2, sigma=0.9), 1, 30))
        unique_ips = int(_clip(rng.lognormal(mean=0.4, sigma=1.0), 1, 40))
        failed = int(_clip(rng.lognormal(mean=2.7, sigma=1.25), 0, 900))
        dst_port = int(rng.choice([22, 22, 21, 3389, 23, 3306, 1433]))
    else:  # pragma: no cover - guarded by caller
        raise ValueError(f"unknown label: {label!r}")

    # Occasional "messy" flows: a small fraction of every class is drawn with
    # extra noise so classes overlap, as real traffic does.
    if rng.random() < 0.18:
        packets = int(max(2, packets * rng.uniform(0.15, 4.0)))
        duration = _clip(duration * rng.uniform(0.2, 4.0), 0.02, 900.0)
        bytes_per_packet = _clip(bytes_per_packet * rng.uniform(0.4, 2.2), 40, 1500)
        unique_ports = int(_clip(unique_ports * rng.uniform(0.1, 6.0), 1, 1500))
        unique_ips = int(_clip(unique_ips * rng.uniform(0.1, 6.0), 1, 3000))
        failed = int(_clip(failed * rng.uniform(0.0, 3.0) + rng.poisson(0.5), 0, 900))

    total_bytes = int(packets * bytes_per_packet)
    ack = max(0, packets - syn - rst)
    # Mean inter-arrival time is derived, with jitter, not independent.
    mean_iat_ms = _clip((duration * 1000.0 / max(packets, 1)) * rng.uniform(0.7, 1.3),
                         0.001, 60000.0)

    return {
        "duration_s": round(duration, 4),
        "packet_count": int(packets),
        "total_bytes": int(total_bytes),
        "syn_count": int(min(syn, packets)),
        "ack_count": int(ack),
        "rst_count": int(min(rst, packets)),
        "unique_dst_ports": int(unique_ports),
        "unique_dst_ips": int(unique_ips),
        "failed_logins": int(failed),
        "mean_iat_ms": round(mean_iat_ms, 4),
        "dst_port": int(dst_port),
        "label": label,
        "synthetic": True,
    }


def generate_dataset(n_per_class: int = 1000, seed: int = 42) -> list[dict]:
    """Return a shuffled list of synthetic labelled flows.

    Parameters
    ----------
    n_per_class : flows generated for each of the four classes
                  (classes are balanced by construction -- real traffic
                  is not, which is one reason these metrics do not
                  transfer to production; see README.md).
    seed        : seed for numpy's Generator; same seed -> same dataset.
    """
    if n_per_class < 10:
        raise ValueError("n_per_class must be at least 10")
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for label in CLASSES:
        for _ in range(n_per_class):
            rows.append(_one_flow(rng, label))
    order = rng.permutation(len(rows))
    return [rows[i] for i in order]
