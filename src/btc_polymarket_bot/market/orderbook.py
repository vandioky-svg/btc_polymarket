from __future__ import annotations

import time
from dataclasses import dataclass, field

from btc_polymarket_bot.core.types import OrderbookQuote


@dataclass(slots=True)
class _BookSide:
    levels: dict[float, float] = field(default_factory=dict)

    def set_level(self, price: float, size: float) -> None:
        if size <= 0:
            self.levels.pop(price, None)
        else:
            self.levels[price] = size


@dataclass(slots=True)
class LocalOrderBook:
    token_id: str
    bids: _BookSide = field(default_factory=_BookSide)
    asks: _BookSide = field(default_factory=_BookSide)
    updated_at: float = 0.0
    tick_size: float | None = None

    @property
    def best_bid(self) -> float | None:
        return max(self.bids.levels) if self.bids.levels else None

    @property
    def best_ask(self) -> float | None:
        return min(self.asks.levels) if self.asks.levels else None

    @property
    def quote(self) -> OrderbookQuote:
        bid = self.best_bid
        ask = self.best_ask
        spread_bps = None
        if bid is not None and ask is not None and ask > 0:
            mid = (bid + ask) / 2.0
            spread_bps = (ask - bid) / mid * 10000.0 if mid > 0 else None
        return OrderbookQuote(
            token_id=self.token_id,
            best_bid=bid,
            best_ask=ask,
            spread_bps=spread_bps,
            updated_at=self.updated_at,
        )


class LocalOrderBookStore:
    """Local Polymarket orderbook state for execution pricing only."""

    def __init__(self) -> None:
        self._books: dict[str, LocalOrderBook] = {}

    def quote(self, token_id: str) -> OrderbookQuote | None:
        book = self._books.get(token_id)
        return None if book is None else book.quote

    def replace_book(
        self,
        *,
        token_id: str,
        bids: list[tuple[float, float]],
        asks: list[tuple[float, float]],
        tick_size: float | None,
        updated_at: float | None = None,
    ) -> OrderbookQuote:
        book = LocalOrderBook(token_id=token_id, tick_size=tick_size, updated_at=time.time() if updated_at is None else updated_at)
        for price, size in bids:
            book.bids.set_level(price, size)
        for price, size in asks:
            book.asks.set_level(price, size)
        self._books[token_id] = book
        return book.quote

    def apply_price_change(
        self,
        *,
        token_id: str,
        side: str,
        price: float,
        size: float,
        updated_at: float | None = None,
    ) -> OrderbookQuote:
        book = self._books.setdefault(token_id, LocalOrderBook(token_id=token_id))
        normalized = side.upper()
        if normalized == "BUY":
            book.bids.set_level(price, size)
        elif normalized == "SELL":
            book.asks.set_level(price, size)
        else:
            raise ValueError(f"unknown orderbook side: {side}")
        book.updated_at = time.time() if updated_at is None else updated_at
        return book.quote

    def set_best_bid_ask(
        self,
        *,
        token_id: str,
        best_bid: float | None,
        best_ask: float | None,
        updated_at: float | None = None,
    ) -> OrderbookQuote:
        book = self._books.setdefault(token_id, LocalOrderBook(token_id=token_id))
        book.bids.levels.clear()
        book.asks.levels.clear()
        if best_bid is not None:
            book.bids.set_level(best_bid, 1.0)
        if best_ask is not None:
            book.asks.set_level(best_ask, 1.0)
        book.updated_at = time.time() if updated_at is None else updated_at
        return book.quote
