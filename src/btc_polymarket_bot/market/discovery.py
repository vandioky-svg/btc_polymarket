from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone

from polymarket import AsyncPublicClient


@dataclass(frozen=True, slots=True)
class BtcUpDownMarket:
    event_id: str
    market_id: str
    slug: str
    title: str
    condition_id: str
    window_open_ts: int
    expiry_ts: int
    accepting_orders: bool
    up_token_id: str
    down_token_id: str
    price_to_beat_metadata: float | None


class BtcFiveMinuteMarketDiscovery:
    """Detect BTC UP/DOWN 5M markets by deterministic Polymarket slug."""

    def __init__(self, client: AsyncPublicClient, round_length_seconds: int = 300) -> None:
        self._client = client
        self._round_length = round_length_seconds

    async def detect(self, *, now_ts: int | None = None, lookback: int = 1, lookahead: int = 3) -> list[BtcUpDownMarket]:
        now = int(time.time()) if now_ts is None else now_ts
        base = now - now % self._round_length
        markets: list[BtcUpDownMarket] = []
        for offset in range(-lookback, lookahead + 1):
            start = base + offset * self._round_length
            slug = f"btc-updown-5m-{start}"
            try:
                event = await self._client.get_event(slug=slug)
            except Exception:
                continue
            if getattr(event.sports, "series_slug", None) != "btc-up-or-down-5m":
                continue
            if not event.markets:
                continue
            market = event.markets[0]
            start_dt = event.schedule.start_time
            end_dt = event.schedule.end_date
            if start_dt is None or end_dt is None:
                continue
            metadata = event.metadata if isinstance(event.metadata, dict) else {}
            ptb_raw = metadata.get("priceToBeat")
            markets.append(
                BtcUpDownMarket(
                    event_id=str(event.id),
                    market_id=str(market.id),
                    slug=str(event.slug),
                    title=str(event.title),
                    condition_id=str(market.condition_id),
                    window_open_ts=int(start_dt.replace(tzinfo=timezone.utc).timestamp()),
                    expiry_ts=int(end_dt.replace(tzinfo=timezone.utc).timestamp()),
                    accepting_orders=bool(market.state.accepting_orders),
                    up_token_id=str(market.outcomes.yes.token_id),
                    down_token_id=str(market.outcomes.no.token_id),
                    price_to_beat_metadata=float(ptb_raw) if ptb_raw is not None else None,
                )
            )
        return sorted(markets, key=lambda item: item.window_open_ts)

    @staticmethod
    def current(markets: list[BtcUpDownMarket], now_ts: int | None = None) -> BtcUpDownMarket | None:
        now = int(time.time()) if now_ts is None else now_ts
        for market in markets:
            if market.window_open_ts <= now < market.expiry_ts:
                return market
        return None

    @staticmethod
    def next(markets: list[BtcUpDownMarket], now_ts: int | None = None) -> BtcUpDownMarket | None:
        now = int(time.time()) if now_ts is None else now_ts
        future = [market for market in markets if market.window_open_ts > now]
        return future[0] if future else None


def utc_iso(ts: int) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).isoformat()
