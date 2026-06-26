from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def normal_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def halflife_decay(dt_seconds: float, halflife_seconds: float) -> float:
    if halflife_seconds <= 0:
        raise ValueError("halflife_seconds must be positive")
    if dt_seconds <= 0:
        return 1.0
    return 0.5 ** (dt_seconds / halflife_seconds)


def weighted_quantile(values: Sequence[float], weights: Sequence[float], q: float) -> float:
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be inside [0, 1]")
    if len(values) != len(weights) or not values:
        raise ValueError("values and weights must be non-empty and equal length")
    pairs = sorted(zip(values, weights, strict=True), key=lambda item: item[0])
    total = float(sum(max(0.0, weight) for _, weight in pairs))
    if total <= 0:
        raise ValueError("weights must contain positive mass")
    target = q * total
    cumulative = 0.0
    for value, weight in pairs:
        cumulative += max(0.0, weight)
        if cumulative >= target:
            return float(value)
    return float(pairs[-1][0])


def hermite_normal_nodes(n: int, mean: float, std: float) -> tuple[np.ndarray, np.ndarray]:
    if n <= 0:
        raise ValueError("n must be positive")
    if std < 0:
        raise ValueError("std must be non-negative")
    nodes, weights = np.polynomial.hermite.hermgauss(n)
    transformed = mean + math.sqrt(2.0) * std * nodes
    normalized_weights = weights / math.sqrt(math.pi)
    return transformed, normalized_weights
