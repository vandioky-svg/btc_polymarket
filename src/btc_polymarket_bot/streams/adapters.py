from __future__ import annotations

import json
import time
from collections.abc import Iterable, Mapping
from typing import Protocol

from btc_polymarket_bot.core.types import ExchangeName, NormalizedTrade, TradeSide


class ExchangeAdapter(Protocol):
    name: ExchangeName
    url: str

    def subscription_payloads(self) -> Iterable[Mapping[str, object] | str]:
        ...

    def parse(self, raw: str, received_at: float | None = None) -> list[NormalizedTrade]:
        ...


class BinanceTradeAdapter:
    name = ExchangeName.BINANCE
    url = "wss://stream.binance.com:9443/ws/btcusdt@trade"

    def subscription_payloads(self) -> Iterable[Mapping[str, object] | str]:
        return ()

    def parse(self, raw: str, received_at: float | None = None) -> list[NormalizedTrade]:
        msg = json.loads(raw)
        if "p" not in msg or "q" not in msg:
            return []
        received = time.time() if received_at is None else received_at
        event_ts = float(msg.get("T", msg.get("E", received * 1000.0))) / 1000.0
        side = TradeSide.SELL if bool(msg.get("m", False)) else TradeSide.BUY
        return [
            NormalizedTrade(
                exchange=self.name,
                trade_id=str(msg.get("t", msg.get("a", ""))),
                timestamp=event_ts,
                received_at=received,
                price=float(msg["p"]),
                quantity=float(msg["q"]),
                side=side,
                latency_ms=max(0.0, (received - event_ts) * 1000.0),
            )
        ]


class BybitTradeAdapter:
    name = ExchangeName.BYBIT
    url = "wss://stream.bybit.com/v5/public/spot"

    def subscription_payloads(self) -> Iterable[Mapping[str, object] | str]:
        return ({"op": "subscribe", "args": ["publicTrade.BTCUSDT"]},)

    def parse(self, raw: str, received_at: float | None = None) -> list[NormalizedTrade]:
        msg = json.loads(raw)
        data = msg.get("data")
        if not isinstance(data, list):
            return []
        received = time.time() if received_at is None else received_at
        trades: list[NormalizedTrade] = []
        for item in data:
            if not isinstance(item, dict) or "p" not in item or "v" not in item:
                continue
            event_ts = float(item.get("T", msg.get("ts", received * 1000.0))) / 1000.0
            side_raw = str(item.get("S", "")).lower()
            side = TradeSide.BUY if side_raw == "buy" else TradeSide.SELL
            trades.append(
                NormalizedTrade(
                    exchange=self.name,
                    trade_id=str(item.get("i", item.get("T", ""))),
                    timestamp=event_ts,
                    received_at=received,
                    price=float(item["p"]),
                    quantity=float(item["v"]),
                    side=side,
                    latency_ms=max(0.0, (received - event_ts) * 1000.0),
                )
            )
        return trades


class OkxTradeAdapter:
    name = ExchangeName.OKX
    url = "wss://ws.okx.com:8443/ws/v5/public"

    def subscription_payloads(self) -> Iterable[Mapping[str, object] | str]:
        return ({"op": "subscribe", "args": [{"channel": "trades", "instId": "BTC-USDT"}]},)

    def parse(self, raw: str, received_at: float | None = None) -> list[NormalizedTrade]:
        msg = json.loads(raw)
        data = msg.get("data")
        if not isinstance(data, list):
            return []
        received = time.time() if received_at is None else received_at
        trades: list[NormalizedTrade] = []
        for item in data:
            if not isinstance(item, dict) or "px" not in item or "sz" not in item:
                continue
            event_ts = float(item.get("ts", received * 1000.0)) / 1000.0
            side = TradeSide.BUY if str(item.get("side", "")).lower() == "buy" else TradeSide.SELL
            trades.append(
                NormalizedTrade(
                    exchange=self.name,
                    trade_id=str(item.get("tradeId", item.get("ts", ""))),
                    timestamp=event_ts,
                    received_at=received,
                    price=float(item["px"]),
                    quantity=float(item["sz"]),
                    side=side,
                    latency_ms=max(0.0, (received - event_ts) * 1000.0),
                )
            )
        return trades


def default_adapters() -> list[ExchangeAdapter]:
    return [BinanceTradeAdapter(), BybitTradeAdapter(), OkxTradeAdapter()]
