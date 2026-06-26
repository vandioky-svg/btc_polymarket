from __future__ import annotations

import math

from btc_polymarket_bot.core.config import VolatilityConfig
from btc_polymarket_bot.core.types import CompositePrice, VolatilityPosterior
from btc_polymarket_bot.models.math_utils import clamp, halflife_decay


class BayesianEWMAVolatility:
    """Inverse-gamma posterior over per-second log-return variance."""

    def __init__(self, config: VolatilityConfig) -> None:
        self._config = config
        self._alpha = config.prior_alpha.value
        self._beta = config.prior_beta.value
        self._last_price: float | None = None
        self._last_second: int | None = None

    @property
    def posterior(self) -> VolatilityPosterior:
        sigma2_mean = self._beta / max(self._alpha - 1.0, 1e-12)
        sigma = max(self._config.min_sigma_per_second.value, math.sqrt(max(0.0, sigma2_mean)))
        var_sigma2 = (
            self._beta * self._beta
            / ((self._alpha - 1.0) ** 2 * max(self._alpha - 2.0, 1e-12))
            if self._alpha > 2.0
            else float("inf")
        )
        return VolatilityPosterior(
            sigma=sigma,
            variance_of_sigma2=var_sigma2,
            alpha=self._alpha,
            beta=self._beta,
        )

    def update(self, composite: CompositePrice) -> VolatilityPosterior:
        second = int(composite.updated_at)
        if self._last_price is None:
            self._last_price = composite.mean
            self._last_second = second
            return self.posterior
        if self._last_second == second:
            return self.posterior

        dt = max(1, second - (self._last_second or second))
        raw_return = math.log(composite.mean / self._last_price)
        per_second_return = raw_return / dt
        capped = clamp(
            per_second_return,
            -self._config.max_single_update_abs_log_return.value,
            self._config.max_single_update_abs_log_return.value,
        )
        decay = halflife_decay(dt, self._config.halflife_seconds.value)
        prior_alpha = self._config.prior_alpha.value
        prior_beta = self._config.prior_beta.value
        self._alpha = prior_alpha + decay * (self._alpha - prior_alpha) + 0.5
        self._beta = prior_beta + decay * (self._beta - prior_beta) + 0.5 * capped * capped
        self._last_price = composite.mean
        self._last_second = second
        return self.posterior

    def reset_widen(self) -> VolatilityPosterior:
        self._alpha = self._config.reset_alpha.value
        self._beta = max(
            self._config.prior_beta.value,
            self._beta * self._config.reset_beta_multiplier.value,
        )
        return self.posterior
