from __future__ import annotations

import math

from btc_polymarket_bot.core.config import load_config
from btc_polymarket_bot.core.types import CompositePrice, DriftPosterior, ProbabilityEstimate, VolatilityPosterior
from btc_polymarket_bot.models.direction import SequentialBayesFactor
from btc_polymarket_bot.models.math_utils import halflife_decay, normal_cdf
from btc_polymarket_bot.models.predictive import BayesianPredictiveEngine
from btc_polymarket_bot.models.volatility import BayesianEWMAVolatility


def test_predictive_matches_closed_form_when_parameter_uncertainty_is_tight() -> None:
    config = load_config("config/bot.yaml")
    engine = BayesianPredictiveEngine(config.predictive)
    sigma = 0.001
    sigma2 = sigma * sigma
    alpha = 1_000_000.0
    beta = sigma2 * (alpha - 1.0)
    mu = 0.00002
    tau = 60.0
    composite = CompositePrice(mean=101.0, variance=0.0, active_exchanges=3, updated_at=1.0)
    estimate = engine.estimate(
        composite=composite,
        ptb=100.0,
        tau_seconds=tau,
        volatility=VolatilityPosterior(sigma=sigma, variance_of_sigma2=0.0, alpha=alpha, beta=beta),
        drift=DriftPosterior(mu=mu, sigma_mu=1e-12, stale=False),
    )
    expected = normal_cdf(
        (math.log(101.0 / 100.0) + (mu - 0.5 * sigma2) * tau) / math.sqrt(sigma2 * tau)
    )
    assert abs(estimate.prob_up - expected) < 2e-4
    assert abs(estimate.prob_up + estimate.prob_down - 1.0) < 1e-12


def test_inverse_gamma_volatility_update_matches_conjugate_formula() -> None:
    config = load_config("config/bot.yaml")
    model = BayesianEWMAVolatility(config.volatility)
    model.update(CompositePrice(mean=100.0, variance=0.0, active_exchanges=3, updated_at=0.0))
    r = 0.001
    posterior = model.update(
        CompositePrice(mean=100.0 * math.exp(r), variance=0.0, active_exchanges=3, updated_at=1.0)
    )
    expected_alpha = config.volatility.prior_alpha.value + 0.5
    expected_beta = config.volatility.prior_beta.value + 0.5 * r * r
    assert abs(posterior.alpha - expected_alpha) < 1e-12
    assert abs(posterior.beta - expected_beta) < 1e-12
    expected_sigma = math.sqrt(expected_beta / (expected_alpha - 1.0))
    assert abs(posterior.sigma - expected_sigma) < 1e-12


def test_halflife_decay_exact_at_one_halflife() -> None:
    assert halflife_decay(30.0, 30.0) == 0.5


def test_sequential_bayes_factor_accumulates_likelihood_ratio() -> None:
    config = load_config("config/bot.yaml")
    engine = SequentialBayesFactor(config.bayes_factor)
    p = 0.6
    estimate = ProbabilityEstimate(p, 1.0 - p, 0.55, 0.65)
    for _ in range(config.bayes_factor.min_evidence_ticks.value):
        state = engine.update(estimate)
    expected_bf = (p / (1.0 - p)) ** config.bayes_factor.min_evidence_ticks.value
    assert abs(state.bayes_factor - expected_bf) < 1e-12
