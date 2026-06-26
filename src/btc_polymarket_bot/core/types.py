from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from math import isfinite
from time import time


class ExchangeName(StrEnum):
    BINANCE = "binance"
    BYBIT = "bybit"
    OKX = "okx"


class TradeSide(StrEnum):
    BUY = "buy"
    SELL = "sell"


class HealthStatus(StrEnum):
    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    HEALTHY = "healthy"
    STALE = "stale"
    FAILED = "failed"


class Direction(StrEnum):
    UP = "UP"
    DOWN = "DOWN"
    NEUTRAL = "NEUTRAL"


@dataclass(frozen=True, slots=True)
class NormalizedTrade:
    exchange: ExchangeName
    trade_id: str
    timestamp: float
    received_at: float
    price: float
    quantity: float
    side: TradeSide
    latency_ms: float

    def __post_init__(self) -> None:
        if self.price <= 0 or self.quantity <= 0:
            raise ValueError("trade price and quantity must be positive")
        for name, value in (
            ("timestamp", self.timestamp),
            ("received_at", self.received_at),
            ("latency_ms", self.latency_ms),
        ):
            if not isfinite(value):
                raise ValueError(f"{name} must be finite")


@dataclass(slots=True)
class ExchangeHealth:
    exchange: ExchangeName
    status: HealthStatus = HealthStatus.DISCONNECTED
    last_tick_at: float | None = None
    latency_p99_ms: float = 0.0
    reconnect_count: int = 0
    latencies_ms: list[float] = field(default_factory=list)

    def mark_tick(self, latency_ms: float, now: float | None = None) -> None:
        self.status = HealthStatus.HEALTHY
        self.last_tick_at = time() if now is None else now
        self.latencies_ms.append(max(0.0, latency_ms))
        if len(self.latencies_ms) > 512:
            del self.latencies_ms[:-512]
        ordered = sorted(self.latencies_ms)
        idx = min(len(ordered) - 1, int(0.99 * (len(ordered) - 1)))
        self.latency_p99_ms = ordered[idx]

    def update_stale(self, stale_after_seconds: float, now: float | None = None) -> None:
        ref = time() if now is None else now
        if self.last_tick_at is None:
            return
        if ref - self.last_tick_at > stale_after_seconds:
            self.status = HealthStatus.STALE

    @property
    def active(self) -> bool:
        return self.status == HealthStatus.HEALTHY


@dataclass(frozen=True, slots=True)
class RoundState:
    round_id: str
    window_open_ts: float
    expiry_ts: float
    ptb: float | None = None
    ptb_confirmed_at: float | None = None

    @property
    def ptb_confirmed(self) -> bool:
        return self.ptb is not None and self.ptb_confirmed_at is not None

    def remaining_seconds(self, now: float) -> float:
        return max(0.0, self.expiry_ts - now)

    def with_ptb(self, price: float, confirmed_at: float) -> RoundState:
        if self.ptb_confirmed:
            return self
        if price <= 0:
            raise ValueError("PTB must be positive")
        return RoundState(
            round_id=self.round_id,
            window_open_ts=self.window_open_ts,
            expiry_ts=self.expiry_ts,
            ptb=price,
            ptb_confirmed_at=confirmed_at,
        )


@dataclass(frozen=True, slots=True)
class CompositePrice:
    mean: float
    variance: float
    active_exchanges: int
    updated_at: float


@dataclass(frozen=True, slots=True)
class VolatilityPosterior:
    sigma: float
    variance_of_sigma2: float
    alpha: float
    beta: float


@dataclass(frozen=True, slots=True)
class DriftPosterior:
    mu: float
    sigma_mu: float
    stale: bool


@dataclass(frozen=True, slots=True)
class ProbabilityEstimate:
    prob_up: float
    prob_down: float
    ci_low: float
    ci_high: float

    def __post_init__(self) -> None:
        total = self.prob_up + self.prob_down
        if abs(total - 1.0) > 1e-12:
            raise ValueError("prob_up + prob_down must equal 1.0")
        if not (0.0 <= self.ci_low <= self.ci_high <= 1.0):
            raise ValueError("credible interval must sit inside [0, 1]")

    @property
    def ci_width(self) -> float:
        return self.ci_high - self.ci_low

    def probability_for(self, direction: Direction) -> float:
        if direction == Direction.UP:
            return self.prob_up
        if direction == Direction.DOWN:
            return self.prob_down
        return 0.5


@dataclass(frozen=True, slots=True)
class DirectionChange:
    prev_direction: Direction
    new_direction: Direction
    prev_prob_up: float
    new_prob_up: float
    bayes_factor_at_change: float
    cause: str


@dataclass(frozen=True, slots=True)
class DirectionState:
    direction: Direction
    bayes_factor: float
    locked: bool = False
    change: DirectionChange | None = None


@dataclass(frozen=True, slots=True)
class BocpdState:
    p_changepoint: float
    regime_changed: bool


@dataclass(frozen=True, slots=True)
class OrderbookQuote:
    token_id: str
    best_bid: float | None
    best_ask: float | None
    spread_bps: float | None
    updated_at: float


@dataclass(frozen=True, slots=True)
class PositionState:
    round_id: str | None = None
    direction: Direction = Direction.NEUTRAL
    token_id: str | None = None
    size: float = 0.0
    entry_price: float = 0.0
    open: bool = False


@dataclass(frozen=True, slots=True)
class RiskDecision:
    blocked: bool
    size_multiplier: float
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ExecutionDecision:
    should_order: bool
    direction: Direction
    token_id: str | None
    limit_price: float | None
    size_usdc: float
    reasons: tuple[str, ...] = ()
