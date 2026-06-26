from __future__ import annotations

import argparse
import asyncio
import logging
import time

from polymarket import AsyncPublicClient

from btc_polymarket_bot.core.config import load_config
from btc_polymarket_bot.core.env import load_env_file
from btc_polymarket_bot.core.logging import StateChangeLogger, configure_logging
from btc_polymarket_bot.core.pipeline import BayesianModelPipeline
from btc_polymarket_bot.execution.engine import ExecutionEngine, TokenMapping
from btc_polymarket_bot.execution.polymarket_client import UnifiedPolymarketClient
from btc_polymarket_bot.market.orderbook import LocalOrderBookStore
from btc_polymarket_bot.market.polymarket_streams import PolymarketPublicStream, PolymarketUserStream
from btc_polymarket_bot.market.round_manager import MarketRoundManager
from btc_polymarket_bot.risk.engine import RiskEngine
from btc_polymarket_bot.streams.adapters import default_adapters
from btc_polymarket_bot.streams.framework import SharedExchangeWebSocketFramework
from btc_polymarket_bot.terminal.ui import CursesTerminal, TerminalState


async def run_bot(config_path: str, *, terminal: bool = True) -> None:
    load_env_file()
    config = load_config(config_path)
    logger = configure_logging(config.logging.level, config.logging.file)
    state_logger = StateChangeLogger(logger)

    terminal_state = TerminalState()
    round_manager = MarketRoundManager(config.round, state_logger)
    orderbooks = LocalOrderBookStore()
    public_client = AsyncPublicClient(logger=logger)
    public_stream = PolymarketPublicStream(
        client=public_client,
        round_config=config.round,
        polymarket_config=config.polymarket,
        round_manager=round_manager,
        orderbooks=orderbooks,
        state_logger=state_logger,
        logger=logger,
    )
    exchange_stream = SharedExchangeWebSocketFramework(
        default_adapters(),
        config.websocket,
        state_logger,
        logger=logger,
    )
    pipeline = BayesianModelPipeline(config, state_logger)
    risk_engine = RiskEngine(config.risk, state_logger)

    trading_client: UnifiedPolymarketClient | None = None
    user_stream: PolymarketUserStream | None = None
    execution: ExecutionEngine | None = None
    if config.polymarket.up_token_id and config.polymarket.down_token_id:
        trading_client = await UnifiedPolymarketClient.create_from_env(config.polymarket)
        token_mapping = TokenMapping(config.polymarket.up_token_id, config.polymarket.down_token_id)
        execution = ExecutionEngine(
            config.execution,
            config.risk,
            token_mapping,
            trading_client,
            pipeline.direction,
            state_logger,
        )
        markets = [config.polymarket.market_id] if config.polymarket.market_id else []
        user_stream = PolymarketUserStream(trading_client.secure_client, markets, state_logger, logger=logger)

    term = CursesTerminal(terminal_state) if terminal else None
    tasks: list[asyncio.Task[None]] = []
    try:
        await public_stream.start()
        await exchange_stream.start()
        if user_stream is not None:
            await user_stream.start()
        if term is not None:
            tasks.append(asyncio.create_task(term.run()))
        await _main_loop(
            config=config,
            logger=logger,
            terminal_state=terminal_state,
            round_manager=round_manager,
            orderbooks=orderbooks,
            exchange_stream=exchange_stream,
            pipeline=pipeline,
            risk_engine=risk_engine,
            execution=execution,
        )
    finally:
        for task in tasks:
            task.cancel()
        await public_stream.stop()
        await exchange_stream.stop()
        if user_stream is not None:
            await user_stream.stop()
        await public_client.close()
        if trading_client is not None:
            await trading_client.close()


async def _main_loop(
    *,
    config,
    logger: logging.Logger,
    terminal_state: TerminalState,
    round_manager: MarketRoundManager,
    orderbooks: LocalOrderBookStore,
    exchange_stream: SharedExchangeWebSocketFramework,
    pipeline: BayesianModelPipeline,
    risk_engine: RiskEngine,
    execution: ExecutionEngine | None,
) -> None:
    while True:
        trade = await exchange_stream.trades()
        round_state = round_manager.current_round
        terminal_state.round_state = round_state
        terminal_state.exchange_health = exchange_stream.health
        snapshot = pipeline.on_trade(
            trade,
            round_state=round_state,
            exchange_health=exchange_stream.health,
        )
        if snapshot is None:
            terminal_state.execution = "models paused: PTB unconfirmed"
            continue
        terminal_state.snapshot = snapshot
        if execution is None or round_state is None:
            continue
        token_id = execution.token_for_direction(snapshot.direction.direction)
        quote = orderbooks.quote(token_id) if token_id else None
        terminal_state.quote = quote
        tau = round_state.remaining_seconds(time.time())
        balance = await execution.collateral_balance_usdc()
        preliminary_size = config.risk.max_usdc.value
        risk = risk_engine.evaluate(
            round_state=round_state,
            tau_seconds=tau,
            active_exchanges=snapshot.composite.active_exchanges,
            probability=snapshot.probability,
            bocpd=snapshot.bocpd,
            quote=quote,
            balance_usdc=balance,
            intended_size_usdc=preliminary_size,
        )
        decision = execution.evaluate_entry(
            round_state=round_state,
            direction_state=snapshot.direction,
            probability=snapshot.probability,
            quote=quote,
            risk=risk,
            balance_usdc=balance,
        )
        terminal_state.execution = "order eligible" if decision.should_order else ",".join(decision.reasons[:3])
        terminal_state.position = execution.position
        if decision.should_order:
            logger.info("executing limit order direction=%s size=%s", decision.direction, decision.size_usdc)
            await execution.execute(decision, round_state)
            terminal_state.position = execution.position


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/bot.yaml")
    parser.add_argument("--no-terminal", action="store_true")
    args = parser.parse_args()
    asyncio.run(run_bot(args.config, terminal=not args.no_terminal))


if __name__ == "__main__":
    main()
