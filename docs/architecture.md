# Architecture And Data Flow

## Directory Structure

```text
btc_polymarket/
  config/bot.yaml
  docs/
  src/btc_polymarket_bot/
    app.py
    calibration/
    core/
    execution/
    market/
    models/
    risk/
    streams/
    terminal/
  tests/
```

## Runtime Flow

```text
Binance / Bybit / OKX spot trades
        |
        v
SharedExchangeWebSocketFramework
        |
        v
NormalizedTrade
        |
        +--> CompositeKalmanFilter -> S, P_S
        +--> BayesianKyleDrift -> mu, sigma_mu
        +--> BayesianEWMAVolatility -> sigma, Var(sigma^2)
                                  |
                                  v
Chainlink RTDS PTB ----------> BayesianPredictiveEngine
                                  |
                                  v
SequentialBayesFactor -> RiskEngine -> ExecutionEngine
                                      ^
                                      |
Polymarket orderbook stream ---------+
```

Polymarket orderbook, token prices, user fills, balances, and positions are isolated
to `market/`, `execution/`, and `terminal/`. The `models/` package imports only
core types and math utilities, so Polymarket market data cannot feed back into
`prob_up`.

## Components

- `streams/adapters.py`: exchange-specific URL, subscription payload, parser only.
- `streams/framework.py`: shared websocket owner for reconnect, heartbeat, stale detection, and health.
- `market/round_manager.py`: automatic rollover and immutable PTB confirmation from Chainlink RTDS.
- `models/`: six Bayesian models required by the task.
- `risk/engine.py`: block/reduce decisions only; it never edits model outputs.
- `execution/engine.py`: entry gating, Kelly sizing, limit-order submission, timeout cancellation.
- `execution/polymarket_client.py`: thin official unified SDK boundary for auth, orders, cancellations, status, and balance.
- `terminal/ui.py`: fixed-panel curses terminal.

## Settlement Invariant

The only settlement comparison represented in code is:

```text
Final Settlement Price > PTB  -> UP
Final Settlement Price <= PTB -> DOWN
```

No component stores or models intraperiod high, low, first touch, first crossing,
or average price.
