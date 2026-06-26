from __future__ import annotations

import asyncio
import logging
from contextlib import suppress
from decimal import Decimal
from typing import Any

from polymarket import AsyncPublicClient, AsyncSecureClient
from polymarket.streams import (
    CryptoPricesChainlinkEvent,
    CryptoPricesSpec,
    MarketBestBidAskEvent,
    MarketBookEvent,
    MarketPriceChangeEvent,
    MarketResolvedEvent,
    MarketSpec,
    UserSpec,
)

from btc_polymarket_bot.core.config import PolymarketConfig, RoundConfig
from btc_polymarket_bot.core.logging import StateChangeLogger
from btc_polymarket_bot.market.orderbook import LocalOrderBookStore
from btc_polymarket_bot.market.round_manager import MarketRoundManager


class PolymarketPublicStream:
    """Unified SDK public streams for Chainlink RTDS PTB and execution orderbook state."""

    def __init__(
        self,
        client: AsyncPublicClient,
        round_config: RoundConfig,
        polymarket_config: PolymarketConfig,
        round_manager: MarketRoundManager,
        orderbooks: LocalOrderBookStore,
        state_logger: StateChangeLogger,
        logger: logging.Logger | None = None,
    ) -> None:
        self._client = client
        self._round_config = round_config
        self._polymarket_config = polymarket_config
        self._round_manager = round_manager
        self._orderbooks = orderbooks
        self._state_logger = state_logger
        self._logger = logger or logging.getLogger("btc_polymarket_bot.polymarket")
        self._task: asyncio.Task[None] | None = None
        self._stop = asyncio.Event()

    async def start(self) -> None:
        self._stop.clear()
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    async def _run(self) -> None:
        specs: list[Any] = [
            CryptoPricesSpec(topic="prices.crypto.chainlink", symbols=[self._round_config.rtds_symbol])
        ]
        token_ids = [
            token_id
            for token_id in (self._polymarket_config.up_token_id, self._polymarket_config.down_token_id)
            if token_id
        ]
        if token_ids:
            specs.append(MarketSpec(token_ids=token_ids, custom_feature_enabled=True))
        async with await self._client.subscribe(specs) as handle:
            async for event in handle:
                if self._stop.is_set():
                    break
                self._handle_event(event)

    def _handle_event(self, event: Any) -> None:
        if isinstance(event, CryptoPricesChainlinkEvent):
            payload = event.payload
            if payload.symbol.lower() == self._round_config.rtds_symbol.lower():
                self._round_manager.update_from_chainlink_tick(
                    price=float(payload.value),
                    tick_ts=float(payload.timestamp) / 1000.0,
                )
            return
        if isinstance(event, MarketBookEvent):
            payload = event.payload
            self._orderbooks.replace_book(
                token_id=str(payload.token_id),
                bids=[(float(level.price), float(level.size)) for level in payload.bids],
                asks=[(float(level.price), float(level.size)) for level in payload.asks],
                tick_size=float(payload.tick_size) if payload.tick_size is not None else None,
                updated_at=payload.timestamp.timestamp() if payload.timestamp is not None else None,
            )
            return
        if isinstance(event, MarketPriceChangeEvent):
            ts = event.payload.timestamp.timestamp() if event.payload.timestamp is not None else None
            for change in event.payload.price_changes:
                self._orderbooks.apply_price_change(
                    token_id=str(change.token_id),
                    side=change.side,
                    price=float(change.price),
                    size=float(change.size),
                    updated_at=ts,
                )
            return
        if isinstance(event, MarketBestBidAskEvent):
            payload = event.payload
            self._orderbooks.set_best_bid_ask(
                token_id=str(payload.token_id),
                best_bid=_decimal_to_float(payload.best_bid),
                best_ask=_decimal_to_float(payload.best_ask),
                updated_at=payload.timestamp.timestamp() if payload.timestamp is not None else None,
            )
            return
        if isinstance(event, MarketResolvedEvent):
            self._state_logger.log(
                "position_close",
                market=event.payload.market,
                winning_token_id=event.payload.winning_token_id,
            )
            return
        self._logger.debug("ignored polymarket event type=%s", type(event).__name__)


class PolymarketUserStream:
    """Unified SDK authenticated user stream for fills, orders, balances, and positions."""

    def __init__(
        self,
        client: AsyncSecureClient,
        markets: list[str],
        state_logger: StateChangeLogger,
        logger: logging.Logger | None = None,
    ) -> None:
        self._client = client
        self._markets = markets
        self._state_logger = state_logger
        self._logger = logger or logging.getLogger("btc_polymarket_bot.polymarket.user")
        self._task: asyncio.Task[None] | None = None
        self._stop = asyncio.Event()

    async def start(self) -> None:
        self._stop.clear()
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    async def _run(self) -> None:
        async with await self._client.subscribe(UserSpec(markets=self._markets or None)) as handle:
            async for event in handle:
                if self._stop.is_set():
                    break
                payload = event.payload
                if event.type == "order":
                    self._state_logger.log(
                        "order_filled" if payload.status == "MATCHED" else "order_submitted",
                        order_id=payload.id,
                        status=payload.status,
                        market=payload.market,
                    )
                elif event.type == "trade":
                    self._state_logger.log(
                        "order_filled",
                        trade_id=payload.id,
                        order_id=payload.taker_order_id,
                        market=payload.market,
                        size=payload.size,
                        price=payload.price,
                    )
                else:
                    self._logger.debug("ignored user event type=%s", event.type)


def _decimal_to_float(value: Decimal | None) -> float | None:
    return None if value is None else float(value)
