# Mathematical Models

## 1. Composite Price: Kalman Filter

The latent efficient price is scalar:

```text
S_t = S_{t-1} + eta_t,       eta_t ~ N(0, Q dt)
y_i = S_t + eps_i,           eps_i ~ N(0, R_i)
```

For each exchange observation, the filter predicts `P <- P + Q dt`, then updates:

```text
K = P / (P + R_i)
S <- S + K(y_i - S)
P <- (1 - K)P
```

`R_i` is learned from each exchange's tick variance. Stale feeds are retained with
expanded `R_i`, not discarded. When fewer than three feeds are active, exported
`P_S` is widened; when fewer than two are active, risk blocks trading.

## 2. Volatility: Bayesian EWMA Inverse-Gamma

Per-second log returns are Gaussian conditional on variance:

```text
r_t | sigma^2 ~ N(0, sigma^2)
sigma^2 ~ InvGamma(alpha, beta)
```

The conjugate update for a weighted return is:

```text
alpha <- alpha_0 + decay(alpha - alpha_0) + 1/2
beta  <- beta_0  + decay(beta  - beta_0)  + r_t^2 / 2
```

The posterior mean variance is `beta / (alpha - 1)` and the posterior variance is
`beta^2 / ((alpha - 1)^2(alpha - 2))`. Returns are capped by config to prevent
single-update spike contamination. No annualization is used.

## 3. Drift / Order Flow: Bayesian Kyle

Signed trade size is mapped to a noisy drift observation:

```text
z_t = sign_t * quantity_t * impact_scale * consensus_multiplier
z_t | mu ~ N(mu, observation_variance)
mu ~ N(mu_0, sigma_mu0^2)
```

The normal-normal Bayesian update is a scalar Kalman update over `mu`. The prior
mean is exactly zero. The posterior decays back toward zero with the configured
60-second halflife. If flow is stale, exported `mu` is zero and uncertainty is
the configured prior uncertainty.

## 4. Settlement Probability: Bayesian Predictive Distribution

Terminal log price is modeled as:

```text
log S_T = log S + (mu - sigma^2/2)tau + sigma sqrt(tau) Z
```

The model integrates over:

- Kalman price uncertainty via `P_S / S^2`
- inverse-gamma posterior uncertainty in `sigma^2`
- normal posterior uncertainty in `mu`

The conditional probability is:

```text
P(UP | mu, sigma^2) =
Phi((log S - log PTB + (mu - sigma^2/2)tau)
    / sqrt(sigma^2 tau + P_S/S^2))
```

`prob_up` is the deterministic quadrature-weighted posterior mean of that
quantity. The 90 percent credible interval is the weighted 5th and 95th
percentile of the posterior probability draws. `prob_down = 1 - prob_up` is
enforced by type validation.

## 5. Direction Stability: Sequential Bayes Factor

The hypotheses are:

```text
H0: DOWN
H1: UP
```

Each probability estimate contributes log evidence:

```text
log BF_10 <- log BF_10 + log(p_up / (1 - p_up))
```

Commit, maintain, reverse, and catastrophic unlock are decided only after the
minimum evidence window. Reversal thresholds exceed commit thresholds, so
hysteresis is encoded in Bayes-factor space rather than probability smoothing.

## 6. Regime Detection: BOCPD

BOCPD maintains a posterior over run length:

```text
P(r_t | x_1:t)
```

with constant hazard `H = 1 / lambda`. Per-second log returns are modeled with a
normal-inverse-gamma predictive distribution. Growth and changepoint probabilities
are updated in log space:

```text
growth_r     = P(r_{t-1}) * p(x_t | r_{t-1}) * (1 - H)
changepoint  = sum_r P(r_{t-1}) * p(x_t | r_{t-1}) * H
```

The exported `p_changepoint` is the posterior mass with recent run length inside
the configured window. BOCPD does not alter `prob_up`, does not choose direction,
and does not block trades by itself.
