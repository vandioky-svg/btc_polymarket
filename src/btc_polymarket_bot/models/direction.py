from __future__ import annotations

import math

from btc_polymarket_bot.core.config import BayesFactorConfig
from btc_polymarket_bot.core.types import (
    Direction,
    DirectionChange,
    DirectionState,
    ProbabilityEstimate,
)
from btc_polymarket_bot.models.math_utils import clamp


class SequentialBayesFactor:
    """Sequential Bayes factor decision engine with hysteresis and position lock."""

    def __init__(self, config: BayesFactorConfig) -> None:
        self._config = config
        self._direction = Direction.NEUTRAL
        self._log_bf = 0.0
        self._ticks = 0
        self._prev_prob_up = 0.5
        self._locked = False

    @property
    def state(self) -> DirectionState:
        return DirectionState(
            direction=self._direction,
            bayes_factor=self.bayes_factor,
            locked=self._locked,
        )

    @property
    def bayes_factor(self) -> float:
        return math.exp(clamp(self._log_bf, -700.0, 700.0))

    def lock_on_entry(self) -> None:
        if self._direction != Direction.NEUTRAL:
            self._locked = True

    def reset_for_round(self) -> None:
        self._direction = Direction.NEUTRAL
        self._log_bf = 0.0
        self._ticks = 0
        self._prev_prob_up = 0.5
        self._locked = False

    def update(self, estimate: ProbabilityEstimate) -> DirectionState:
        eps = self._config.epsilon_probability.value
        p = clamp(estimate.prob_up, eps, 1.0 - eps)
        self._log_bf += math.log(p / (1.0 - p))
        self._ticks += 1
        if self._ticks < self._config.min_evidence_ticks.value:
            self._prev_prob_up = estimate.prob_up
            return self.state

        bf = self.bayes_factor
        prev = self._direction
        cause: str | None = None
        commit = self._config.commit_threshold.value
        reversal = self._config.reversal_threshold.value
        catastrophic = self._config.catastrophic_threshold.value

        if self._locked:
            if self._direction == Direction.DOWN and bf > catastrophic:
                self._direction = Direction.UP
                self._locked = False
                cause = "catastrophic_bf_unlock_up"
            elif self._direction == Direction.UP and bf < 1.0 / catastrophic:
                self._direction = Direction.DOWN
                self._locked = False
                cause = "catastrophic_bf_unlock_down"
        elif self._direction == Direction.NEUTRAL:
            if bf > commit:
                self._direction = Direction.UP
                cause = "commit_up"
            elif bf < 1.0 / commit:
                self._direction = Direction.DOWN
                cause = "commit_down"
        elif self._direction == Direction.DOWN and bf > reversal:
            self._direction = Direction.UP
            cause = "reversal_up"
        elif self._direction == Direction.UP and bf < 1.0 / reversal:
            self._direction = Direction.DOWN
            cause = "reversal_down"

        change = None
        if cause is not None and prev != self._direction:
            change = DirectionChange(
                prev_direction=prev,
                new_direction=self._direction,
                prev_prob_up=self._prev_prob_up,
                new_prob_up=estimate.prob_up,
                bayes_factor_at_change=bf,
                cause=cause,
            )
        self._prev_prob_up = estimate.prob_up
        return DirectionState(
            direction=self._direction,
            bayes_factor=bf,
            locked=self._locked,
            change=change,
        )
