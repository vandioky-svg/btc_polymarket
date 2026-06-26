from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from btc_polymarket_bot.core.config import KyleConfig
from btc_polymarket_bot.core.types import DriftPosterior, ExchangeName, NormalizedTrade, TradeSide
from btc_polymarket_bot.models.math_utils import halflife_decay


@dataclass(frozen=True, slots=True)
class _FlowMark:
    exchange: ExchangeName
    signed: int
    timestamp: float


class BayesianKyleDrift:
    """Bayesian Kyle-style drift posterior from signed cross-exchange order flow."""

    def __init__(self, config: KyleConfig) -> None:
        self._config = config
        self._mean = config.prior_mean.value
        self._variance = config.prior_variance.value
        self._last_update_at: float | None = None
        self._last_trade_at: float | None = None
        self._recent: deque[_FlowMark] = deque()

    @property
    def posterior(self) -> DriftPosterior:
        return DriftPosterior(
            mu=self._mean,
            sigma_mu=math.sqrt(max(0.0, self._variance)),
            stale=False,
        )

    def update(self, trade: NormalizedTrade) -> DriftPosterior:
        if self._last_update_at is not None:
            dt = max(0.0, trade.received_at - self._last_update_at)
            decay = halflife_decay(dt, self._config.halflife_seconds.value)
            prior_mean = self._config.prior_mean.value
            prior_variance = self._config.prior_variance.value
            self._mean = prior_mean + decay * (self._mean - prior_mean)
            self._variance = prior_variance + decay * (self._variance - prior_variance)
        self._last_update_at = trade.received_at
        self._last_trade_at = trade.received_at

        sign = 1 if trade.side == TradeSide.BUY else -1
        self._recent.append(_FlowMark(trade.exchange, sign, trade.received_at))
        cutoff = trade.received_at - self._config.consensus_window_seconds.value
        while self._recent and self._recent[0].timestamp < cutoff:
            self._recent.popleft()

        multiplier = self._consensus_multiplier(sign)
        observation = sign * trade.quantity * self._config.impact_scale.value * multiplier
        obs_var = self._config.observation_variance.value / max(multiplier, 1e-12)
        kalman_gain = self._variance / (self._variance + obs_var)
        self._mean = self._mean + kalman_gain * (observation - self._mean)
        self._variance = max(1e-18, (1.0 - kalman_gain) * self._variance)
        return self.posterior

    def stale_aware_posterior(self, now: float) -> DriftPosterior:
        if self._last_trade_at is None or now - self._last_trade_at > self._config.stale_revert_seconds.value:
            return DriftPosterior(
                mu=self._config.prior_mean.value,
                sigma_mu=math.sqrt(self._config.prior_variance.value),
                stale=True,
            )
        return self.posterior

    def _consensus_multiplier(self, sign: int) -> float:
        signs_by_exchange: dict[ExchangeName, int] = {}
        for mark in self._recent:
            signs_by_exchange[mark.exchange] = mark.signed
        agreeing = sum(1 for value in signs_by_exchange.values() if value == sign)
        if agreeing >= 3:
            return self._config.consensus_all_multiplier.value
        if agreeing <= 1:
            return self._config.consensus_one_multiplier.value
        return 1.0
