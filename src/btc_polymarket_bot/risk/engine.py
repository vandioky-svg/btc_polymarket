from __future__ import annotations

from btc_polymarket_bot.core.config import RiskConfig
from btc_polymarket_bot.core.logging import StateChangeLogger
from btc_polymarket_bot.core.types import (
    BocpdState,
    OrderbookQuote,
    ProbabilityEstimate,
    RiskDecision,
    RoundState,
)


class RiskEngine:
    """Risk gate that may block trades or reduce size without altering model outputs."""

    def __init__(self, config: RiskConfig, state_logger: StateChangeLogger) -> None:
        self._config = config
        self._state_logger = state_logger

    def evaluate(
        self,
        *,
        round_state: RoundState | None,
        tau_seconds: float,
        active_exchanges: int,
        probability: ProbabilityEstimate,
        bocpd: BocpdState,
        quote: OrderbookQuote | None,
        balance_usdc: float,
        intended_size_usdc: float,
    ) -> RiskDecision:
        reasons: list[str] = []
        reductions: list[float] = []

        if round_state is None or not round_state.ptb_confirmed:
            reasons.append("ptb_unconfirmed")
        if active_exchanges < self._config.min_active_exchanges.value:
            reasons.append("fewer_than_two_active_exchanges")
        if tau_seconds <= self._config.min_entry_time_seconds.value:
            reasons.append("tau_below_minimum")
        if balance_usdc < intended_size_usdc + self._config.balance_buffer_usdc.value:
            reasons.append("balance_insufficient")

        if reasons:
            decision = RiskDecision(blocked=True, size_multiplier=0.0, reasons=tuple(reasons))
            self._state_logger.log("risk_block", reasons=",".join(reasons))
            return decision

        if active_exchanges < self._config.full_size_active_exchanges.value:
            reductions.append(0.5)
            reasons.append("fewer_than_three_active_exchanges")
        if bocpd.p_changepoint > self._config.elevated_changepoint_probability.value:
            reductions.append(0.5)
            reasons.append("elevated_changepoint_probability")
        if probability.ci_width > self._config.max_probability_ci_width.value:
            reductions.append(0.0)
            reasons.append("probability_ci_too_wide")
        elif probability.ci_width > self._config.max_probability_ci_width.value * 0.75:
            reductions.append(0.5)
            reasons.append("probability_ci_wide")
        if abs(probability.prob_up - 0.5) < self._config.near_coinflip_width.value:
            reductions.append(0.5)
            reasons.append("probability_near_coinflip")
        if quote is None or quote.best_ask is None:
            reductions.append(0.0)
            reasons.append("missing_execution_quote")
        elif quote.spread_bps is not None and quote.spread_bps > self._config.max_spread_bps.value:
            reductions.append(0.5)
            reasons.append("wide_polymarket_spread")

        multiplier = min(reductions) if reductions else 1.0
        blocked = multiplier <= 0.0
        event = "risk_block" if blocked else "risk_reduce"
        if reasons:
            self._state_logger.log(event, reasons=",".join(reasons), multiplier=multiplier)
        return RiskDecision(blocked=blocked, size_multiplier=multiplier, reasons=tuple(reasons))
