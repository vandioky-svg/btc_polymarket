from __future__ import annotations

import math

from btc_polymarket_bot.core.config import RoundConfig
from btc_polymarket_bot.core.logging import StateChangeLogger
from btc_polymarket_bot.core.types import RoundState


class MarketRoundManager:
    """Owns round rollover and immutable PTB confirmation from Chainlink RTDS ticks."""

    def __init__(self, config: RoundConfig, state_logger: StateChangeLogger) -> None:
        self._config = config
        self._state_logger = state_logger
        self._round: RoundState | None = None

    @property
    def current_round(self) -> RoundState | None:
        return self._round

    def update_from_chainlink_tick(self, price: float, tick_ts: float) -> RoundState:
        length = self._config.length_seconds.value
        window_open = math.floor(tick_ts / length) * length
        expiry = window_open + length
        round_id = str(int(window_open))
        if self._round is None:
            self._round = RoundState(round_id=round_id, window_open_ts=window_open, expiry_ts=expiry)
            self._state_logger.log("round_start", round_id=round_id, window_open=window_open, expiry=expiry)
        elif tick_ts >= self._round.expiry_ts:
            self._state_logger.log(
                "round_rollover",
                prev_round_id=self._round.round_id,
                new_round_id=round_id,
            )
            self._round = RoundState(round_id=round_id, window_open_ts=window_open, expiry_ts=expiry)
            self._state_logger.log("round_start", round_id=round_id, window_open=window_open, expiry=expiry)

        confirmation_lag = tick_ts - self._round.window_open_ts
        can_confirm_ptb = 0.0 <= confirmation_lag <= self._config.ptb_confirmation_max_lag_seconds.value
        if not self._round.ptb_confirmed and can_confirm_ptb:
            self._round = self._round.with_ptb(price, tick_ts)
            self._state_logger.log(
                "ptb_confirm",
                round_id=self._round.round_id,
                ptb=price,
                confirmed_at=tick_ts,
            )
        return self._round
