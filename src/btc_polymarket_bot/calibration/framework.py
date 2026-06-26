from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True, slots=True)
class CalibrationBin:
    low: float
    high: float
    count: int
    mean_probability: float
    empirical_frequency: float


@dataclass(frozen=True, slots=True)
class CalibrationReport:
    brier_score: float
    log_loss: float
    bins: tuple[CalibrationBin, ...]


def binary_calibration_report(
    predictions: Iterable[float],
    outcomes: Iterable[int],
    *,
    bins: int = 10,
) -> CalibrationReport:
    preds = list(predictions)
    ys = list(outcomes)
    if len(preds) != len(ys) or not preds:
        raise ValueError("predictions and outcomes must be non-empty and equal length")
    eps = 1e-12
    brier = sum((p - y) ** 2 for p, y in zip(preds, ys, strict=True)) / len(preds)
    log_loss = -sum(
        y * math.log(min(1.0 - eps, max(eps, p)))
        + (1 - y) * math.log(min(1.0 - eps, max(eps, 1.0 - p)))
        for p, y in zip(preds, ys, strict=True)
    ) / len(preds)
    rows: list[CalibrationBin] = []
    for idx in range(bins):
        low = idx / bins
        high = (idx + 1) / bins
        items = [(p, y) for p, y in zip(preds, ys, strict=True) if low <= p < high or (idx == bins - 1 and p == 1.0)]
        if not items:
            rows.append(CalibrationBin(low, high, 0, 0.0, 0.0))
            continue
        rows.append(
            CalibrationBin(
                low=low,
                high=high,
                count=len(items),
                mean_probability=sum(p for p, _ in items) / len(items),
                empirical_frequency=sum(y for _, y in items) / len(items),
            )
        )
    return CalibrationReport(brier_score=brier, log_loss=log_loss, bins=tuple(rows))
