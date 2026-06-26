# BTC Polymarket Bayesian Bot

Async Python trading bot for BTC UP/DOWN 5 minute Polymarket rounds.

The probability model uses only external BTC spot exchange data from Binance,
Bybit, and OKX plus the immutable Chainlink RTDS PTB. Polymarket market data is
isolated to execution pricing, order state, balances, and position state.

## Install

```powershell
python -m pip install -e .[dev,terminal]
```

## Run

```powershell
btc-polymarket-bot --config config/bot.yaml
```

## Verify

```powershell
pytest
```

## Deliverables

- Architecture and data flow: `docs/architecture.md`
- Model derivations: `docs/math_models.md`
- Calibration framework: `docs/calibration.md`
- Known risks and limitations: `docs/risks.md`
- Configuration with parameter justifications: `config/bot.yaml`
