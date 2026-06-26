from __future__ import annotations

import asyncio
import curses
import time
from dataclasses import dataclass, field

from btc_polymarket_bot.core.pipeline import ModelSnapshot
from btc_polymarket_bot.core.types import ExchangeHealth, ExchangeName, OrderbookQuote, PositionState, RoundState


@dataclass(slots=True)
class TerminalState:
    round_state: RoundState | None = None
    snapshot: ModelSnapshot | None = None
    position: PositionState = field(default_factory=PositionState)
    exchange_health: dict[ExchangeName, ExchangeHealth] = field(default_factory=dict)
    polymarket_health: str = "disconnected"
    execution: str = "idle"
    alerts: list[str] = field(default_factory=list)
    quote: OrderbookQuote | None = None


class CursesTerminal:
    """Fixed-panel operator terminal with no scrolling."""

    PANEL_TITLES = (
        "ROUND + PTB",
        "COMPOSITE PRICE",
        "PROBABILITY",
        "DIRECTION + BAYES FACTOR",
        "REGIME",
        "POSITION + P&L",
        "EXECUTION",
        "EXCHANGE HEALTH x3",
        "POLYMARKET HEALTH",
        "ALERTS",
    )

    def __init__(self, state: TerminalState, refresh_seconds: float = 0.5) -> None:
        self._state = state
        self._refresh_seconds = refresh_seconds
        self._stop = asyncio.Event()

    async def run(self) -> None:
        await asyncio.to_thread(self._run_blocking)

    def stop(self) -> None:
        self._stop.set()

    def _run_blocking(self) -> None:
        curses.wrapper(self._draw_loop)

    def _draw_loop(self, screen: curses.window) -> None:
        curses.curs_set(0)
        screen.nodelay(True)
        while not self._stop.is_set():
            screen.erase()
            self._draw(screen)
            screen.refresh()
            if screen.getch() in (ord("q"), ord("Q")):
                self.stop()
                break
            time.sleep(self._refresh_seconds)

    def _draw(self, screen: curses.window) -> None:
        height, width = screen.getmaxyx()
        rows = 5
        panel_h = max(3, height // rows)
        panel_w = max(20, width // 2)
        panels = [self._panel_lines(title) for title in self.PANEL_TITLES]
        for idx, lines in enumerate(panels):
            y = (idx // 2) * panel_h
            x = (idx % 2) * panel_w
            self._box(screen, y, x, min(panel_h, height - y), min(panel_w, width - x), lines)

    def _box(self, screen: curses.window, y: int, x: int, h: int, w: int, lines: list[str]) -> None:
        if h <= 1 or w <= 2:
            return
        title = lines[0][: max(0, w - 4)]
        try:
            screen.addstr(y, x, "+" + "-" * (w - 2) + "+")
            screen.addstr(y, x + 2, title)
            for row in range(1, h - 1):
                screen.addstr(y + row, x, "|")
                screen.addstr(y + row, x + w - 1, "|")
            screen.addstr(y + h - 1, x, "+" + "-" * (w - 2) + "+")
            for row, line in enumerate(lines[1 : h - 1], start=1):
                screen.addstr(y + row, x + 1, line[: max(0, w - 2)].ljust(max(0, w - 2)))
        except curses.error:
            return

    def _panel_lines(self, title: str) -> list[str]:
        state = self._state
        snap = state.snapshot
        if title == "ROUND + PTB":
            r = state.round_state
            return [
                title,
                f"round: {r.round_id if r else 'none'}",
                f"ptb: {r.ptb if r and r.ptb is not None else 'unconfirmed'}",
                f"tau: {r.remaining_seconds(time.time()):.1f}s" if r else "tau: n/a",
            ]
        if title == "COMPOSITE PRICE":
            c = snap.composite if snap else None
            return [title, f"S: {c.mean:.2f}" if c else "S: paused", f"P_S: {c.variance:.6f}" if c else "P_S: paused"]
        if title == "PROBABILITY":
            p = snap.probability if snap else None
            return [
                title,
                f"prob_up: {p.prob_up:.4f}" if p else "prob_up: paused",
                f"ci90: [{p.ci_low:.4f}, {p.ci_high:.4f}]" if p else "ci90: paused",
            ]
        if title == "DIRECTION + BAYES FACTOR":
            d = snap.direction if snap else None
            return [title, f"direction: {d.direction.value if d else 'NEUTRAL'}", f"BF10: {d.bayes_factor:.3f}" if d else "BF10: 1.000"]
        if title == "REGIME":
            b = snap.bocpd if snap else None
            return [title, f"p_changepoint: {b.p_changepoint:.4f}" if b else "p_changepoint: paused"]
        if title == "POSITION + P&L":
            pos = state.position
            return [title, f"open: {pos.open}", f"direction: {pos.direction.value}", f"size: {pos.size:.4f}"]
        if title == "EXECUTION":
            q = state.quote
            return [title, state.execution, f"ask: {q.best_ask:.4f}" if q and q.best_ask else "ask: n/a"]
        if title == "EXCHANGE HEALTH x3":
            lines = [title]
            for name in (ExchangeName.BINANCE, ExchangeName.BYBIT, ExchangeName.OKX):
                h = state.exchange_health.get(name)
                lines.append(f"{name.value}: {h.status.value if h else 'missing'}")
            return lines
        if title == "POLYMARKET HEALTH":
            return [title, state.polymarket_health]
        return [title, *state.alerts[-4:]]
