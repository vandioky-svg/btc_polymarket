from __future__ import annotations

import asyncio
import json
import logging
import time
from contextlib import suppress
from typing import Any

import websockets

from btc_polymarket_bot.core.config import WebSocketConfig
from btc_polymarket_bot.core.logging import StateChangeLogger
from btc_polymarket_bot.core.types import ExchangeHealth, ExchangeName, HealthStatus, NormalizedTrade
from btc_polymarket_bot.streams.adapters import ExchangeAdapter


class SharedExchangeWebSocketFramework:
    """One websocket framework that owns connection, reconnect, heartbeat, and health."""

    def __init__(
        self,
        adapters: list[ExchangeAdapter],
        config: WebSocketConfig,
        state_logger: StateChangeLogger,
        logger: logging.Logger | None = None,
    ) -> None:
        self._adapters = adapters
        self._config = config
        self._state_logger = state_logger
        self._logger = logger or logging.getLogger("btc_polymarket_bot.streams")
        self._queue: asyncio.Queue[NormalizedTrade] = asyncio.Queue(maxsize=config.queue_maxsize.value)
        self._health = {adapter.name: ExchangeHealth(adapter.name) for adapter in adapters}
        self._tasks: list[asyncio.Task[None]] = []
        self._stop = asyncio.Event()

    @property
    def health(self) -> dict[ExchangeName, ExchangeHealth]:
        return self._health

    async def start(self) -> None:
        self._stop.clear()
        self._tasks = [asyncio.create_task(self._run_adapter(adapter)) for adapter in self._adapters]
        self._tasks.append(asyncio.create_task(self._stale_monitor()))

    async def stop(self) -> None:
        self._stop.set()
        for task in self._tasks:
            task.cancel()
        for task in self._tasks:
            with suppress(asyncio.CancelledError):
                await task
        self._tasks.clear()

    async def trades(self) -> NormalizedTrade:
        return await self._queue.get()

    async def _run_adapter(self, adapter: ExchangeAdapter) -> None:
        backoff = self._config.reconnect_initial_seconds.value
        while not self._stop.is_set():
            health = self._health[adapter.name]
            try:
                health.status = HealthStatus.CONNECTING
                async with websockets.connect(
                    adapter.url,
                    ping_interval=self._config.heartbeat_interval_seconds.value,
                    ping_timeout=self._config.heartbeat_interval_seconds.value,
                    close_timeout=5,
                ) as ws:
                    health.status = HealthStatus.HEALTHY
                    self._state_logger.log("exchange_connect", exchange=adapter.name.value)
                    backoff = self._config.reconnect_initial_seconds.value
                    for payload in adapter.subscription_payloads():
                        await ws.send(payload if isinstance(payload, str) else json.dumps(payload))
                    async for raw in ws:
                        if self._stop.is_set():
                            break
                        received = time.time()
                        trades = adapter.parse(str(raw), received_at=received)
                        for trade in trades:
                            health.mark_tick(trade.latency_ms, now=received)
                            await self._queue.put(trade)
            except asyncio.CancelledError:
                raise
            except Exception as error:
                health.reconnect_count += 1
                health.status = HealthStatus.FAILED
                self._state_logger.log(
                    "exchange_disconnect",
                    exchange=adapter.name.value,
                    reason=type(error).__name__,
                )
                self._logger.warning("exchange websocket failed: %s %s", adapter.name, error)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2.0, self._config.reconnect_max_seconds.value)
                self._state_logger.log("exchange_recover", exchange=adapter.name.value)

    async def _stale_monitor(self) -> None:
        while not self._stop.is_set():
            now = time.time()
            for health in self._health.values():
                previous = health.status
                health.update_stale(self._config.stale_threshold_seconds.value, now=now)
                if previous != HealthStatus.STALE and health.status == HealthStatus.STALE:
                    self._state_logger.log("exchange_disconnect", exchange=health.exchange.value, reason="stale")
            await asyncio.sleep(max(0.25, self._config.stale_threshold_seconds.value / 3.0))
