# Calibration Framework

Calibration is evaluated offline round by round. Each record must contain:

- immutable PTB
- final settlement price
- timestamped `prob_up`
- 90 percent credible interval
- exchange health state
- BOCPD `p_changepoint`
- active round id

## Probability Calibration

Use `calibration.framework.binary_calibration_report` to compute:

- Brier score
- log loss
- reliability bins comparing mean predicted probability to empirical UP frequency

The expected diagnostic is not maximum sharpness. It is stable reliability:
predictions around 0.60 should settle UP roughly 60 percent of the time over a
large sample.

## Model-Level Checks

- Kalman: compare composite estimate against held-out exchange observations and
  verify residual variance increases when feeds are stale.
- Volatility: verify posterior predictive coverage of one-second log returns and
  no annualization in output units.
- Kyle: verify drift reverts to zero when flow is stale and strengthens only when
  signed flow persists.
- Predictive: verify `prob_up + prob_down = 1` and tau-to-zero convergence.
- Bayes Factor: verify minimum tick window, commit, reversal, and catastrophic
  unlock thresholds.
- BOCPD: inject synthetic volatility jumps and measure changepoint detection
  delay without look-ahead.

## Execution Calibration

Execution is evaluated separately from probability:

- limit order fill rate
- slippage against local orderbook at decision time
- EV after explicit fee settings
- cancelled order rate after timeout

Polymarket orderbook and token prices must not be included in probability
calibration features.
