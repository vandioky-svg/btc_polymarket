from __future__ import annotations

import math

import numpy as np
from scipy.special import gammaln

from btc_polymarket_bot.core.config import BocpdConfig
from btc_polymarket_bot.core.types import BocpdState, CompositePrice


class BayesianOnlineChangepointDetection:
    """Adams and MacKay BOCPD with normal-inverse-gamma predictive density."""

    def __init__(self, config: BocpdConfig) -> None:
        self._config = config
        self._log_r = np.array([0.0], dtype=float)
        self._mu = np.array([config.prior_mean.value], dtype=float)
        self._kappa = np.array([config.prior_kappa.value], dtype=float)
        self._alpha = np.array([config.prior_alpha.value], dtype=float)
        self._beta = np.array([config.prior_beta.value], dtype=float)
        self._last_price: float | None = None
        self._last_second: int | None = None

    def update(self, composite: CompositePrice) -> BocpdState:
        second = int(composite.updated_at)
        if self._last_price is None:
            self._last_price = composite.mean
            self._last_second = second
            return BocpdState(p_changepoint=0.0, regime_changed=False)
        if self._last_second == second:
            return self.state
        dt = max(1, second - (self._last_second or second))
        x = math.log(composite.mean / self._last_price) / dt
        self._last_price = composite.mean
        self._last_second = second
        return self._update_return(x)

    @property
    def state(self) -> BocpdState:
        probs = np.exp(self._log_r - _logsumexp(self._log_r))
        window = min(self._config.changepoint_window_seconds.value, len(probs) - 1)
        p_cp = float(probs[: window + 1].sum()) if window >= 0 else 0.0
        return BocpdState(
            p_changepoint=p_cp,
            regime_changed=p_cp > self._config.threshold.value,
        )

    def _update_return(self, x: float) -> BocpdState:
        hazard = min(1.0, max(0.0, 1.0 / self._config.hazard_lambda_seconds.value))
        log_h = math.log(max(hazard, 1e-12))
        log_1mh = math.log(max(1.0 - hazard, 1e-12))
        pred = np.array(
            [
                _student_t_logpdf(
                    x,
                    mu=float(mu),
                    kappa=float(kappa),
                    alpha=float(alpha),
                    beta=max(float(beta), self._config.predictive_variance_floor.value),
                )
                for mu, kappa, alpha, beta in zip(
                    self._mu, self._kappa, self._alpha, self._beta, strict=True
                )
            ],
            dtype=float,
        )
        growth = self._log_r + pred + log_1mh
        changepoint = _logsumexp(self._log_r + pred + log_h)
        new_log_r = np.concatenate(([changepoint], growth))
        new_log_r -= _logsumexp(new_log_r)

        prior_mu = self._config.prior_mean.value
        prior_kappa = self._config.prior_kappa.value
        prior_alpha = self._config.prior_alpha.value
        prior_beta = self._config.prior_beta.value
        mu_n = (self._kappa * self._mu + x) / (self._kappa + 1.0)
        kappa_n = self._kappa + 1.0
        alpha_n = self._alpha + 0.5
        beta_n = self._beta + (self._kappa * (x - self._mu) ** 2) / (2.0 * (self._kappa + 1.0))

        self._mu = np.concatenate(([prior_mu], mu_n))
        self._kappa = np.concatenate(([prior_kappa], kappa_n))
        self._alpha = np.concatenate(([prior_alpha], alpha_n))
        self._beta = np.concatenate(([prior_beta], beta_n))
        self._log_r = new_log_r

        max_len = self._config.max_run_length.value + 1
        if len(self._log_r) > max_len:
            self._log_r = self._log_r[:max_len]
            self._mu = self._mu[:max_len]
            self._kappa = self._kappa[:max_len]
            self._alpha = self._alpha[:max_len]
            self._beta = self._beta[:max_len]
            self._log_r -= _logsumexp(self._log_r)
        return self.state


def _student_t_logpdf(x: float, *, mu: float, kappa: float, alpha: float, beta: float) -> float:
    nu = 2.0 * alpha
    scale2 = beta * (kappa + 1.0) / (alpha * kappa)
    scale2 = max(scale2, 1e-18)
    z2 = (x - mu) * (x - mu) / (nu * scale2)
    return (
        gammaln((nu + 1.0) / 2.0)
        - gammaln(nu / 2.0)
        - 0.5 * math.log(nu * math.pi * scale2)
        - ((nu + 1.0) / 2.0) * math.log1p(z2)
    )


def _logsumexp(values: np.ndarray) -> float:
    max_value = float(np.max(values))
    return max_value + math.log(float(np.exp(values - max_value).sum()))
