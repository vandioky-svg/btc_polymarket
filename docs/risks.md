# Known Risks And Limitations

- The default config contains operational starting values with written
  justifications; they are not a substitute for live calibration.
- Chainlink RTDS delivery latency can delay PTB confirmation. The model pauses
  until PTB is confirmed.
- A Kalman Gaussian noise assumption can understate uncertainty during exchange
  outages or abnormal microstructure events. Risk blocks below two active feeds.
- Kyle drift is intentionally conservative and reverts to zero when stale; it may
  miss short-lived informed flow.
- BOCPD can detect structural breaks with delay. It widens volatility uncertainty
  and informs risk, but it never directly changes probability or direction.
- Polymarket unified SDK behavior can change while the package is beta. The
  execution adapter is intentionally thin so SDK upgrades are localized.
- Limit orders can fail, partially fill, or become stale before cancellation.
- This bot is not arbitrage and not guaranteed profitable; it trades only a
  calibrated directional settlement probability edge.
