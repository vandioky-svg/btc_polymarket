from __future__ import annotations

import logging

from btc_polymarket_bot.core.config import load_config
from btc_polymarket_bot.core.logging import StateChangeLogger
from btc_polymarket_bot.core.pipeline import BayesianModelPipeline
from btc_polymarket_bot.core.types import (
    CompositePrice,
    Direction,
    ExchangeHealth,
    ExchangeName,
    HealthStatus,
    NormalizedTrade,
    RoundState,
    TradeSide,
)
from btc_polymarket_bot.models.direction import SequentialBayesFactor
from btc_polymarket_bot.models.kyle import BayesianKyleDrift
from btc_polymarket_bot.models.predictive import BayesianPredictiveEngine
from btc_polymarket_bot.models.volatility import BayesianEWMAVolatility


def _config():
    return load_config("config/bot.yaml")


def _health() -> dict[ExchangeName, ExchangeHealth]:
    return {
        name: ExchangeHealth(name, status=HealthStatus.HEALTHY, last_tick_at=1.0)
        for name in ExchangeName
    }


def _trade(ts: float, price: float, side: TradeSide = TradeSide.BUY) -> NormalizedTrade:
    return NormalizedTrade(
        exchange=ExchangeName.BINANCE,
        trade_id=str(ts),
        timestamp=ts,
        received_at=ts,
        price=price,
        quantity=0.1,
        side=side,
        latency_ms=0.0,
    )


def test_pipeline_pauses_until_ptb_confirmed() -> None:
    config = _config()
    pipeline = BayesianModelPipeline(config, StateChangeLogger(logging.getLogger("test")))
    unconfirmed = RoundState(round_id="0", window_open_ts=0.0, expiry_ts=300.0)
    assert pipeline.on_trade(_trade(1.0, 100.0), round_state=unconfirmed, exchange_health=_health()) is None


def test_predictive_probability_invariant_and_expiry_convergence() -> None:
    config = _config()
    vol = BayesianEWMAVolatility(config.volatility).posterior
    drift = BayesianKyleDrift(config.kyle).posterior
    engine = BayesianPredictiveEngine(config.predictive)
    above = engine.estimate(
        CompositePrice(mean=101.0, variance=0.01, active_exchanges=3, updated_at=1.0),
        ptb=100.0,
        tau_seconds=0.0,
        volatility=vol,
        drift=drift,
    )
    assert above.prob_up == 1.0
    at = engine.estimate(
        CompositePrice(mean=100.0, variance=0.01, active_exchanges=3, updated_at=2.0),
        ptb=100.0,
        tau_seconds=0.0,
        volatility=vol,
        drift=drift,
    )
    assert at.prob_up == 0.5
    live = engine.estimate(
        CompositePrice(mean=100.5, variance=1.0, active_exchanges=3, updated_at=3.0),
        ptb=100.0,
        tau_seconds=120.0,
        volatility=vol,
        drift=drift,
    )
    assert abs(live.prob_up + live.prob_down - 1.0) < 1e-12
    assert 0.0 <= live.ci_low <= live.ci_high <= 1.0


def test_kyle_stale_reverts_to_zero() -> None:
    config = _config()
    kyle = BayesianKyleDrift(config.kyle)
    kyle.update(_trade(1.0, 100.0, TradeSide.BUY))
    stale = kyle.stale_aware_posterior(100.0)
    assert stale.stale
    assert stale.mu == 0.0


def test_direction_min_evidence_window() -> None:
    config = _config()
    direction = SequentialBayesFactor(config.bayes_factor)
    from btc_polymarket_bot.core.types import ProbabilityEstimate

    for _ in range(config.bayes_factor.min_evidence_ticks.value - 1):
        state = direction.update(ProbabilityEstimate(0.9, 0.1, 0.85, 0.95))
        assert state.direction == Direction.NEUTRAL
    state = direction.update(ProbabilityEstimate(0.9, 0.1, 0.85, 0.95))
    assert state.direction == Direction.UP
