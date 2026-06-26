from __future__ import annotations

import logging

from btc_polymarket_bot.core.config import load_config
from btc_polymarket_bot.core.logging import StateChangeLogger
from btc_polymarket_bot.market.round_manager import MarketRoundManager


def test_config_loads_and_requires_three_exchanges() -> None:
    config = load_config("config/bot.yaml")
    assert sorted(exchange.name for exchange in config.exchanges if exchange.enabled) == [
        "binance",
        "bybit",
        "okx",
    ]
    assert config.bayes_factor.reversal_threshold.value > config.bayes_factor.commit_threshold.value


def test_round_ptb_is_first_chainlink_tick_and_immutable() -> None:
    config = load_config("config/bot.yaml")
    manager = MarketRoundManager(config.round, StateChangeLogger(logging.getLogger("test")))
    round_state = manager.update_from_chainlink_tick(price=100.0, tick_ts=600.1)
    assert round_state.ptb == 100.0
    same_round = manager.update_from_chainlink_tick(price=101.0, tick_ts=601.0)
    assert same_round.ptb == 100.0
    next_round = manager.update_from_chainlink_tick(price=102.0, tick_ts=900.0)
    assert next_round.round_id == "900"
    assert next_round.ptb == 102.0


def test_round_does_not_confirm_ptb_from_late_startup_tick() -> None:
    config = load_config("config/bot.yaml")
    manager = MarketRoundManager(config.round, StateChangeLogger(logging.getLogger("test")))
    round_state = manager.update_from_chainlink_tick(price=100.0, tick_ts=650.0)
    assert round_state.round_id == "600"
    assert not round_state.ptb_confirmed
