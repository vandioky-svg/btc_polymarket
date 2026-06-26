from __future__ import annotations

import logging
from pathlib import Path
from typing import Any


STATE_CHANGE_EVENTS = {
    "exchange_connect",
    "exchange_disconnect",
    "exchange_recover",
    "round_start",
    "ptb_confirm",
    "round_rollover",
    "direction_change",
    "regime_change",
    "order_submitted",
    "order_filled",
    "order_cancelled",
    "position_open",
    "position_close",
    "risk_block",
    "risk_reduce",
    "critical_error",
}


def configure_logging(level: str, file_path: str) -> logging.Logger:
    logger = logging.getLogger("btc_polymarket_bot")
    logger.setLevel(level.upper())
    logger.handlers.clear()
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S%z",
    )
    stream = logging.StreamHandler()
    stream.setFormatter(formatter)
    logger.addHandler(stream)
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


class StateChangeLogger:
    def __init__(self, logger: logging.Logger) -> None:
        self._logger = logger

    def log(self, event: str, **fields: Any) -> None:
        if event not in STATE_CHANGE_EVENTS:
            raise ValueError(f"unsupported state-change event: {event}")
        payload = " ".join(f"{key}={value}" for key, value in sorted(fields.items()))
        self._logger.info("event=%s %s", event, payload)
