from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from btc_polymarket_bot.core.config import ExecutionConfig, RiskConfig
from btc_polymarket_bot.core.logging import StateChangeLogger
from btc_polymarket_bot.core.types import (
    Direction,
    DirectionState,
    ExecutionDecision,
    OrderbookQuote,
    PositionState,
    ProbabilityEstimate,
    RiskDecision,
    RoundState,
)
from btc_polymarket_bot.execution.polymarket_client import PolymarketTradingClient
from btc_polymarket_bot.models.direction import SequentialBayesFactor


@dataclass(slots=True)
class TokenMapping:
    up_token_id: str | None = None
    down_token_id: str | None = None
    round_tokens: dict[str, tuple[str, str]] = field(default_factory=dict)

    def set_round(self, round_id: str, *, up_token_id: str, down_token_id: str) -> None:
        self.round_tokens[round_id] = (up_token_id, down_token_id)

    def token_for(self, direction: Direction, round_id: str | None = None) -> str | None:
        up_token_id = self.up_token_id
        down_token_id = self.down_token_id
        if round_id is not None and round_id in self.round_tokens:
            up_token_id, down_token_id = self.round_tokens[round_id]
        if direction == Direction.UP:
            return up_token_id
        if direction == Direction.DOWN:
            return down_token_id
        return None


class ExecutionEngine:
    """Limit-order execution engine. Polymarket prices never feed probability models."""

    def __init__(
        self,
        execution_config: ExecutionConfig,
        risk_config: RiskConfig,
        token_mapping: TokenMapping,
        client: PolymarketTradingClient,
        direction_engine: SequentialBayesFactor,
        state_logger: StateChangeLogger,
    ) -> None:
        self._execution_config = execution_config
        self._risk_config = risk_config
        self._tokens = token_mapping
        self._client = client
        self._direction_engine = direction_engine
        self._state_logger = state_logger
        self._position = PositionState()

    @property
    def position(self) -> PositionState:
        return self._position

    def token_for_direction(self, direction: Direction, round_id: str | None = None) -> str | None:
        return self._tokens.token_for(direction, round_id)

    async def collateral_balance_usdc(self) -> float:
        return await self._client.get_collateral_balance_usdc()

    def evaluate_entry(
        self,
        *,
        round_state: RoundState | None,
        direction_state: DirectionState,
        probability: ProbabilityEstimate,
        quote: OrderbookQuote | None,
        risk: RiskDecision,
        balance_usdc: float,
    ) -> ExecutionDecision:
        reasons: list[str] = []
        direction = direction_state.direction
        token_id = self._tokens.token_for(direction, round_state.round_id if round_state else None)

        if direction == Direction.NEUTRAL:
            reasons.append("direction_neutral")
        if token_id is None:
            reasons.append("missing_token_id")
        if quote is None or quote.best_ask is None:
            reasons.append("missing_best_ask")
        if risk.blocked:
            reasons.extend(risk.reasons)
        if round_state is None or not round_state.ptb_confirmed:
            reasons.append("ptb_unconfirmed")
        if self._position.open and self._position.round_id == (round_state.round_id if round_state else None):
            if self._position.direction == direction:
                reasons.append("same_direction_position_open")

        p = probability.probability_for(direction)
        if p <= self._execution_config.entry_threshold.value:
            reasons.append("probability_below_entry_threshold")

        if reasons:
            return ExecutionDecision(False, direction, token_id, None, 0.0, tuple(reasons))

        assert quote is not None and quote.best_ask is not None and token_id is not None
        limit_price = min(
            0.9999,
            quote.best_ask * (1.0 + self._execution_config.max_slippage_bps.value / 10000.0),
        )
        fee = self._execution_config.taker_fee_bps.value / 10000.0
        expected_value = p - limit_price - fee
        if expected_value <= 0:
            return ExecutionDecision(False, direction, token_id, limit_price, 0.0, ("expected_value_non_positive",))

        base_size = self._kelly_size_usdc(probability=p, price=limit_price, balance_usdc=balance_usdc)
        size = base_size * risk.size_multiplier
        if size < self._risk_config.min_usdc.value:
            return ExecutionDecision(False, direction, token_id, limit_price, size, ("size_below_floor",))
        size = min(size, self._risk_config.max_usdc.value)
        return ExecutionDecision(True, direction, token_id, limit_price, size, ())

    async def execute(self, decision: ExecutionDecision, round_state: RoundState) -> str | None:
        if not decision.should_order:
            return None
        if decision.token_id is None or decision.limit_price is None:
            raise ValueError("valid execution decision requires token_id and limit_price")
        shares = decision.size_usdc / decision.limit_price
        order_id = await self._client.place_limit_order(
            token_id=decision.token_id,
            price=decision.limit_price,
            size=shares,
            side="BUY",
            post_only=self._execution_config.post_only.value,
            builder_code=self._execution_config.builder_code,
        )
        self._state_logger.log(
            "order_submitted",
            order_id=order_id,
            direction=decision.direction.value,
            price=decision.limit_price,
            size_usdc=decision.size_usdc,
        )
        await asyncio.sleep(self._execution_config.order_timeout_seconds.value)
        open_size = await self._client.order_open_size(order_id)
        if open_size > 0:
            await self._client.cancel_order(order_id)
            self._state_logger.log("order_cancelled", order_id=order_id, reason="timeout")
            return None
        self._position = PositionState(
            round_id=round_state.round_id,
            direction=decision.direction,
            token_id=decision.token_id,
            size=shares,
            entry_price=decision.limit_price,
            open=True,
        )
        self._direction_engine.lock_on_entry()
        self._state_logger.log(
            "position_open",
            round_id=round_state.round_id,
            direction=decision.direction.value,
            token_id=decision.token_id,
            size=shares,
            entry_price=decision.limit_price,
        )
        return order_id

    def _kelly_size_usdc(self, *, probability: float, price: float, balance_usdc: float) -> float:
        if price <= 0.0 or price >= 1.0:
            return 0.0
        fraction = max(0.0, (probability - price) / (1.0 - price))
        fraction *= self._risk_config.fractional_kelly.value
        available = max(0.0, balance_usdc - self._risk_config.balance_buffer_usdc.value)
        return min(available * fraction, self._risk_config.max_usdc.value)
