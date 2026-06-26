from __future__ import annotations

from dataclasses import dataclass

from btc_polymarket_bot.core.config import BotConfig
from btc_polymarket_bot.core.logging import StateChangeLogger
from btc_polymarket_bot.core.types import (
    BocpdState,
    CompositePrice,
    Direction,
    DirectionState,
    DriftPosterior,
    ExchangeHealth,
    ExchangeName,
    NormalizedTrade,
    ProbabilityEstimate,
    RoundState,
    VolatilityPosterior,
)
from btc_polymarket_bot.models.bocpd import BayesianOnlineChangepointDetection
from btc_polymarket_bot.models.direction import SequentialBayesFactor
from btc_polymarket_bot.models.kalman import CompositeKalmanFilter
from btc_polymarket_bot.models.kyle import BayesianKyleDrift
from btc_polymarket_bot.models.predictive import BayesianPredictiveEngine
from btc_polymarket_bot.models.volatility import BayesianEWMAVolatility


@dataclass(frozen=True, slots=True)
class ModelSnapshot:
    composite: CompositePrice
    volatility: VolatilityPosterior
    drift: DriftPosterior
    probability: ProbabilityEstimate
    direction: DirectionState
    bocpd: BocpdState


class BayesianModelPipeline:
    """Signal pipeline from normalized external trades to calibrated direction state."""

    def __init__(self, config: BotConfig, state_logger: StateChangeLogger) -> None:
        self.kalman = CompositeKalmanFilter(config.kalman, config.exchanges)
        self.volatility = BayesianEWMAVolatility(config.volatility)
        self.kyle = BayesianKyleDrift(config.kyle)
        self.predictive = BayesianPredictiveEngine(config.predictive)
        self.direction = SequentialBayesFactor(config.bayes_factor)
        self.bocpd = BayesianOnlineChangepointDetection(config.bocpd)
        self._state_logger = state_logger
        self._last_round_id: str | None = None
        self._regime_elevated = False

    def reset_for_round(self, round_state: RoundState) -> None:
        if self._last_round_id != round_state.round_id:
            self.direction.reset_for_round()
            self.predictive.reset_for_round()
            self._regime_elevated = False
            self._last_round_id = round_state.round_id

    def on_trade(
        self,
        trade: NormalizedTrade,
        *,
        round_state: RoundState | None,
        exchange_health: dict[ExchangeName, ExchangeHealth],
    ) -> ModelSnapshot | None:
        if round_state is None or not round_state.ptb_confirmed:
            return None
        self.reset_for_round(round_state)
        composite = self.kalman.update(trade, exchange_health)
        bocpd_state = self.bocpd.update(composite)
        if bocpd_state.regime_changed and not self._regime_elevated:
            self._regime_elevated = True
            self.volatility.reset_widen()
            self._state_logger.log(
                "regime_change",
                round_id=round_state.round_id,
                p_changepoint=bocpd_state.p_changepoint,
            )
        elif not bocpd_state.regime_changed:
            self._regime_elevated = False
        volatility = self.volatility.update(composite)
        drift = self.kyle.update(trade)
        drift = self.kyle.stale_aware_posterior(trade.received_at)
        assert round_state.ptb is not None
        probability = self.predictive.estimate(
            composite=composite,
            ptb=round_state.ptb,
            tau_seconds=round_state.remaining_seconds(trade.received_at),
            volatility=volatility,
            drift=drift,
        )
        direction = self.direction.update(probability)
        if direction.change is not None:
            change = direction.change
            self._state_logger.log(
                "direction_change",
                prev_direction=change.prev_direction.value,
                new_direction=change.new_direction.value,
                prev_prob_up=change.prev_prob_up,
                new_prob_up=change.new_prob_up,
                bayes_factor_at_change=change.bayes_factor_at_change,
                cause=change.cause,
            )
        return ModelSnapshot(
            composite=composite,
            volatility=volatility,
            drift=drift,
            probability=probability,
            direction=direction,
            bocpd=bocpd_state,
        )

    @staticmethod
    def neutral_direction() -> DirectionState:
        return DirectionState(direction=Direction.NEUTRAL, bayes_factor=1.0)
