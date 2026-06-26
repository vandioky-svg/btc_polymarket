from __future__ import annotations

import logging

import pytest

from btc_polymarket_bot.core.config import load_config
from btc_polymarket_bot.core.logging import StateChangeLogger
from btc_polymarket_bot.core.types import (
    BocpdState,
    Direction,
    DirectionState,
    OrderbookQuote,
    ProbabilityEstimate,
    RiskDecision,
    RoundState,
    TradeSide,
)
from btc_polymarket_bot.execution.engine import ExecutionEngine, TokenMapping
from btc_polymarket_bot.models.direction import SequentialBayesFactor
from btc_polymarket_bot.risk.engine import RiskEngine
from btc_polymarket_bot.streams.adapters import BinanceTradeAdapter, BybitTradeAdapter, OkxTradeAdapter


class FakeClient:
    async def get_collateral_balance_usdc(self) -> float:
        return 100.0

    async def place_limit_order(self, **kwargs) -> str:
        return "order-1"

    async def cancel_order(self, order_id: str) -> None:
        self.cancelled = order_id

    async def order_open_size(self, order_id: str) -> float:
        return 0.0


def test_exchange_adapters_normalize_trade_sides() -> None:
    binance = BinanceTradeAdapter().parse('{"t":1,"T":1000,"p":"100","q":"0.2","m":false}', received_at=2.0)[0]
    bybit = BybitTradeAdapter().parse('{"data":[{"T":1000,"p":"100","v":"0.2","S":"Sell","i":"x"}]}', received_at=2.0)[0]
    okx = OkxTradeAdapter().parse('{"data":[{"ts":"1000","px":"100","sz":"0.2","side":"buy","tradeId":"x"}]}', received_at=2.0)[0]
    assert binance.side == TradeSide.BUY
    assert bybit.side == TradeSide.SELL
    assert okx.side == TradeSide.BUY


def test_risk_blocks_without_two_active_exchanges() -> None:
    config = load_config("config/bot.yaml")
    risk = RiskEngine(config.risk, StateChangeLogger(logging.getLogger("test")))
    decision = risk.evaluate(
        round_state=RoundState("0", 0.0, 300.0, 100.0, 0.0),
        tau_seconds=100.0,
        active_exchanges=1,
        probability=ProbabilityEstimate(0.7, 0.3, 0.65, 0.75),
        bocpd=BocpdState(0.0, False),
        quote=OrderbookQuote("up", 0.55, 0.56, 100.0, 1.0),
        balance_usdc=100.0,
        intended_size_usdc=10.0,
    )
    assert decision.blocked
    assert "fewer_than_two_active_exchanges" in decision.reasons


@pytest.mark.asyncio
async def test_execution_places_limit_when_all_conditions_pass() -> None:
    config = load_config("config/bot.yaml")
    direction_engine = SequentialBayesFactor(config.bayes_factor)
    engine = ExecutionEngine(
        config.execution,
        config.risk,
        TokenMapping("up", "down"),
        FakeClient(),
        direction_engine,
        StateChangeLogger(logging.getLogger("test")),
    )
    decision = engine.evaluate_entry(
        round_state=RoundState("0", 0.0, 300.0, 100.0, 0.0),
        direction_state=DirectionState(Direction.UP, bayes_factor=10.0),
        probability=ProbabilityEstimate(0.75, 0.25, 0.70, 0.80),
        quote=OrderbookQuote("up", 0.52, 0.53, 100.0, 1.0),
        risk=RiskDecision(False, 1.0, ()),
        balance_usdc=100.0,
    )
    assert decision.should_order
    order_id = await engine.execute(decision, RoundState("0", 0.0, 300.0, 100.0, 0.0))
    assert order_id == "order-1"
    assert engine.position.open
