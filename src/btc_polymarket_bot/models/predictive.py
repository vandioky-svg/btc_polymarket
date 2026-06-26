
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import invgamma

from btc_polymarket_bot.core.config import PredictiveConfig
from btc_polymarket_bot.core.types import (
    CompositePrice,
    DriftPosterior,
    ProbabilityEstimate,
    VolatilityPosterior,
)
from btc_polymarket_bot.models.math_utils import (
    clamp,
    halflife_decay,
    hermite_normal_nodes,
    normal_cdf,
    weighted_quantile,
)


@dataclass(slots=True)
class _SmoothedInputs:
    log_s: float | None = None
    sigma: float | None = None
    mu: float | None = None
    updated_at: float | None = None


class BayesianPredictiveEngine:
    """Posterior predictive probability of final BTC price settling above PTB."""

    def __init__(self, config: PredictiveConfig) -> None:
        self._config = config
        self._smooth = _SmoothedInputs()

    def reset_for_round(self) -> None:
        self._smooth = _SmoothedInputs()

    def estimate(
        self,
        composite: CompositePrice,
        ptb: float,
        tau_seconds: float,
        volatility: VolatilityPosterior,
        drift: DriftPosterior,
    ) -> ProbabilityEstimate:
        if ptb <= 0:
            raise ValueError("PTB must be positive")
        if composite.mean <= 0:
            raise ValueError("composite price must be positive")

        if tau_seconds <= self._config.expiry_epsilon_seconds.value:
            if abs(composite.mean - ptb) <= math.sqrt(max(composite.variance, 0.0)):
                prob_up = 0.5 if composite.mean == ptb else (1.0 if composite.mean > ptb else 0.0)
            else:
                prob_up = 1.0 if composite.mean > ptb else 0.0
            return ProbabilityEstimate(
                prob_up=prob_up,
                prob_down=1.0 - prob_up,
                ci_low=prob_up,
                ci_high=prob_up,
            )

        log_s, sigma, mu = self._smoothed(composite, volatility.sigma, drift.mu)
        log_ptb = math.log(ptb)
        log_s_variance = max(0.0, composite.variance / (composite.mean * composite.mean))
        n = self._config.quadrature_points.value
        sigma2_values, sigma2_weights = self._sigma2_nodes(volatility, n)
        mu_values, mu_weights = hermite_normal_nodes(n, mu, drift.sigma_mu)

        probabilities: list[float] = []
        weights: list[float] = []
        weighted_sum = 0.0
        total_weight = 0.0
        for sigma2, sigma_weight in zip(sigma2_values, sigma2_weights, strict=True):
            sigma2 = max(sigma * sigma / (self._config.max_sigma_draws_multiplier.value ** 2), sigma2)
            for mu_i, mu_weight in zip(mu_values, mu_weights, strict=True):
                terminal_variance = max(1e-18, sigma2 * tau_seconds + log_s_variance)
                z = (log_s - log_ptb + (mu_i - 0.5 * sigma2) * tau_seconds) / math.sqrt(
                    terminal_variance
                )
                p = clamp(normal_cdf(z), 0.0, 1.0)
                weight = float(sigma_weight * mu_weight)
                probabilities.append(p)
                weights.append(weight)
                weighted_sum += p * weight
                total_weight += weight

        prob_up = clamp(weighted_sum / total_weight, 0.0, 1.0)
        mass = self._config.credible_interval_mass.value
        low_q = (1.0 - mass) / 2.0
        high_q = 1.0 - low_q
        ci_low = clamp(weighted_quantile(probabilities, weights, low_q), 0.0, 1.0)
        ci_high = clamp(weighted_quantile(probabilities, weights, high_q), 0.0, 1.0)
        return ProbabilityEstimate(
            prob_up=prob_up,
            prob_down=1.0 - prob_up,
            ci_low=ci_low,
            ci_high=ci_high,
        )

    def _smoothed(
        self,
        composite: CompositePrice,
        sigma: float,
        mu: float,
    ) -> tuple[float, float, float]:
        current_log_s = math.log(composite.mean)
        if self._smooth.updated_at is None:
            self._smooth.log_s = current_log_s
            self._smooth.sigma = sigma
            self._smooth.mu = mu
            self._smooth.updated_at = composite.updated_at
        else:
            dt = max(0.0, composite.updated_at - self._smooth.updated_at)
            decay = halflife_decay(dt, self._config.input_smoothing_halflife_seconds.value)
            self._smooth.log_s = decay * (self._smooth.log_s or current_log_s) + (1.0 - decay) * current_log_s
            self._smooth.sigma = decay * (self._smooth.sigma or sigma) + (1.0 - decay) * sigma
            self._smooth.mu = decay * (self._smooth.mu or mu) + (1.0 - decay) * mu
            self._smooth.updated_at = composite.updated_at
        return self._smooth.log_s or current_log_s, self._smooth.sigma or sigma, self._smooth.mu or mu

    def _sigma2_nodes(
        self,
        volatility: VolatilityPosterior,
        n: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        qs = np.linspace(0.5 / n, 1.0 - 0.5 / n, n)
        raw = invgamma.ppf(qs, a=volatility.alpha, scale=volatility.beta)
        cap = (volatility.sigma * self._config.max_sigma_draws_multiplier.value) ** 2
        values = np.clip(raw, 1e-18, cap)
        weights = np.full(n, 1.0 / n)
        return values, weights
