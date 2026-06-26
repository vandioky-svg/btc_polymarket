from __future__ import annotations

import argparse
import asyncio
import logging
import time

from polymarket import AsyncPublicClient
from polymarket.streams import CryptoPricesSpec

from btc_polymarket_bot.core.config import load_config
from btc_polymarket_bot.core.env import load_env_file
from btc_polymarket_bot.core.logging import StateChangeLogger
from btc_polymarket_bot.market.discovery import BtcFiveMinuteMarketDiscovery, utc_iso
from btc_polymarket_bot.market.round_manager import MarketRoundManager


async def detect_market_and_ptb(config_path: str, *, wait_next: bool, timeout_seconds: float) -> int:
    load_env_file()
    config = load_config(config_path)
    logger = logging.getLogger("btc_polymarket_bot.diagnostics")
    client = AsyncPublicClient(logger=logger)
    try:
        now = int(time.time())
        discovery = BtcFiveMinuteMarketDiscovery(client, config.round.length_seconds.value)
        markets = await discovery.detect(now_ts=now, lookback=2, lookahead=4)
        current = discovery.current(markets, now_ts=now)
        next_market = discovery.next(markets, now_ts=now)
        print(f"detected_markets={len(markets)} now={utc_iso(now)}")
        for market in markets:
            tag = "current" if current == market else "next" if next_market == market else "nearby"
            print(
                "market",
                tag,
                market.slug,
                f"open={utc_iso(market.window_open_ts)}",
                f"expiry={utc_iso(market.expiry_ts)}",
                f"accepting_orders={market.accepting_orders}",
                f"ptb_metadata={market.price_to_beat_metadata}",
            )
        target = next_market if wait_next else current
        if target is None:
            print("ptb_status=not_tested reason=no_target_market")
            return 2

        round_manager = MarketRoundManager(config.round, StateChangeLogger(logger))
        handle = await client.subscribe(CryptoPricesSpec(topic="prices.crypto.chainlink", symbols=[config.round.rtds_symbol]))
        deadline = time.time() + timeout_seconds
        try:
            while time.time() < deadline:
                remaining = max(0.1, deadline - time.time())
                try:
                    event = await asyncio.wait_for(handle.__anext__(), timeout=remaining)
                except TimeoutError:
                    break
                tick_ts = float(event.payload.timestamp) / 1000.0
                if event.payload.symbol.lower() != config.round.rtds_symbol.lower():
                    continue
                state = round_manager.update_from_chainlink_tick(float(event.payload.value), tick_ts)
                if state.round_id == str(target.window_open_ts) and state.ptb_confirmed:
                    print(
                        "ptb_status=confirmed",
                        f"round_id={state.round_id}",
                        f"ptb={state.ptb}",
                        f"confirmed_at={utc_iso(int(state.ptb_confirmed_at or tick_ts))}",
                    )
                    return 0
            print("ptb_status=timeout", f"target_round={target.slug}", f"timeout_seconds={timeout_seconds}")
            return 3
        finally:
            await handle.close()
    finally:
        await client.close()


async def print_current_markets(config_path: str) -> int:
    load_env_file()
    config = load_config(config_path)
    client = AsyncPublicClient()
    try:
        now = int(time.time())
        markets = await BtcFiveMinuteMarketDiscovery(
            client,
            config.round.length_seconds.value,
        ).detect(now_ts=now, lookback=2, lookahead=4)
        for market in markets:
            print(f"slug={market.slug}")
            print(f"  title={market.title}")
            print(f"  open={utc_iso(market.window_open_ts)} expiry={utc_iso(market.expiry_ts)}")
            print(f"  market_id={market.market_id}")
            print(f"  condition_id={market.condition_id}")
            print(f"  up_token_id={market.up_token_id}")
            print(f"  down_token_id={market.down_token_id}")
            print(f"  accepting_orders={market.accepting_orders}")
            print(f"  metadata_price_to_beat={market.price_to_beat_metadata}")
        return 0 if markets else 2
    finally:
        await client.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/bot.yaml")
    parser.add_argument("--wait-next", action="store_true")
    parser.add_argument("--markets", action="store_true")
    parser.add_argument("--timeout", type=float, default=390.0)
    args = parser.parse_args()
    if args.markets:
        raise SystemExit(asyncio.run(print_current_markets(args.config)))
    raise SystemExit(asyncio.run(detect_market_and_ptb(args.config, wait_next=args.wait_next, timeout_seconds=args.timeout)))


if __name__ == "__main__":
    main()
