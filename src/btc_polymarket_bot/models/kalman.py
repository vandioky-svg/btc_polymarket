from __future__ import annotations

from dataclasses import dataclass

from btc_polymarket_bot.core.config import ExchangeConfig, KalmanConfig
from btc_polymarket_bot.core.types import (
    CompositePrice,
    ExchangeHealth,
    ExchangeName,
    HealthStatus,
    NormalizedTrade,
)
from btc_polymarket_bot.models.math_utils import clamp


@dataclass(slots=True)
class _ExchangeNoise:
    variance: float
    last_price: float | None = None

    def update(self, price: float, min_variance: float) -> None:
        if self.last_price is not None:
            diff = price - self.last_price
            sample = diff * diff
            self.variance = max(min_variance, 0.97 * self.variance + 0.03 * sample)
        self.last_price = price


class CompositeKalmanFilter:
    """Scalar Kalman filter for latent efficient BTC price."""

    def __init__(self, config: KalmanConfig, exchanges: list[ExchangeConfig]) -> None:
        self._config = config
        self._mean: float | None = None
        self._variance = config.initial_state_variance.value
        self._last_update_at: float | None = None
        self._noise = {
            ExchangeName(exchange.name): _ExchangeNoise(exchange.observation_noise_initial.value)
            for exchange in exchanges
        }
        self._stale_multipliers = {
            ExchangeName(exchange.name): exchange.stale_noise_multiplier.value
            for exchange in exchanges
        }

    @property
    def initialized(self) -> bool:
        return self._mean is not None

    def update(
        self,
        trade: NormalizedTrade,
        health: dict[ExchangeName, ExchangeHealth],
    ) -> CompositePrice:
        noise = self._noise[trade.exchange]
        noise.update(trade.price, self._config.min_observation_variance.value)

        if self._mean is None:
            self._mean = trade.price
            self._last_update_at = trade.received_at
        else:
            dt = max(0.0, trade.received_at - (self._last_update_at or trade.received_at))
            self._variance += self._config.process_noise_per_second.value * dt
            self._last_update_at = trade.received_at

        observation_variance = max(
            self._config.min_observation_variance.value,
            noise.variance,
        )
        exchange_health = health.get(trade.exchange)
        if exchange_health is not None and exchange_health.status == HealthStatus.STALE:
            observation_variance *= self._stale_multipliers[trade.exchange]

        assert self._mean is not None
        kalman_gain = self._variance / (self._variance + observation_variance)
        self._mean = self._mean + kalman_gain * (trade.price - self._mean)
        self._variance = max(
            self._config.min_observation_variance.value,
            (1.0 - kalman_gain) * self._variance,
        )

        active = sum(1 for item in health.values() if item.active)
        output_variance = self._variance
        if active < 3:
            missing = 3 - active
            output_variance *= self._config.inactive_exchange_variance_multiplier.value ** missing
        output_variance = clamp(output_variance, self._config.min_observation_variance.value, 1e12)
        return CompositePrice(
            mean=self._mean,
            variance=output_variance,
            active_exchanges=active,
            updated_at=trade.received_at,
        )
