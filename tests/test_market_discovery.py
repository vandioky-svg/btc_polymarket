from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import pytest

from btc_polymarket_bot.market.discovery import BtcFiveMinuteMarketDiscovery


@dataclass
class _State:
    accepting_orders: bool


@dataclass
class _Outcome:
    token_id: str


@dataclass
class _Outcomes:
    yes: _Outcome
    no: _Outcome


@dataclass
class _Sports:
    series_slug: str


@dataclass
class _Schedule:
    start_time: datetime
    end_date: datetime


@dataclass
class _Market:
    id: str
    condition_id: str
    state: _State
    outcomes: _Outcomes


@dataclass
class _Event:
    id: str
    slug: str
    title: str
    sports: _Sports
    schedule: _Schedule
    markets: tuple[_Market, ...]
    metadata: dict


class _Client:
    async def get_event(self, *, slug: str):
        if slug != "btc-updown-5m-300":
            raise RuntimeError("not found")
        return _Event(
            id="e",
            slug=slug,
            title="Bitcoin Up or Down - test",
            sports=_Sports("btc-up-or-down-5m"),
            schedule=_Schedule(
                datetime.fromtimestamp(300, timezone.utc),
                datetime.fromtimestamp(600, timezone.utc),
            ),
            markets=(
                _Market(
                    id="m",
                    condition_id="c",
                    state=_State(True),
                    outcomes=_Outcomes(_Outcome("up"), _Outcome("down")),
                ),
            ),
            metadata={"priceToBeat": 100.5},
        )


@pytest.mark.asyncio
async def test_discovery_detects_timestamp_slug_market() -> None:
    discovery = BtcFiveMinuteMarketDiscovery(_Client(), round_length_seconds=300)
    markets = await discovery.detect(now_ts=300, lookback=0, lookahead=0)
    assert len(markets) == 1
    market = markets[0]
    assert market.slug == "btc-updown-5m-300"
    assert market.up_token_id == "up"
    assert market.down_token_id == "down"
    assert market.price_to_beat_metadata == 100.5
