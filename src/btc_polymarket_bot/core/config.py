from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, PositiveFloat, PositiveInt, model_validator


class ConfigError(ValueError):
    """Raised when configuration is missing a required explicit value."""


class JustifiedFloat(BaseModel):
    value: float
    justification: str = Field(min_length=1)


class JustifiedInt(BaseModel):
    value: int
    justification: str = Field(min_length=1)


class JustifiedBool(BaseModel):
    value: bool
    justification: str = Field(min_length=1)


class ExchangeConfig(BaseModel):
    name: Literal["binance", "bybit", "okx"]
    enabled: bool = True
    observation_noise_initial: JustifiedFloat
    stale_noise_multiplier: JustifiedFloat


class WebSocketConfig(BaseModel):
    stale_threshold_seconds: JustifiedFloat
    heartbeat_interval_seconds: JustifiedFloat
    reconnect_initial_seconds: JustifiedFloat
    reconnect_max_seconds: JustifiedFloat
    queue_maxsize: JustifiedInt


class KalmanConfig(BaseModel):
    process_noise_per_second: JustifiedFloat
    initial_state_variance: JustifiedFloat
    inactive_exchange_variance_multiplier: JustifiedFloat
    min_observation_variance: JustifiedFloat


class VolatilityConfig(BaseModel):
    halflife_seconds: JustifiedFloat
    prior_alpha: JustifiedFloat
    prior_beta: JustifiedFloat
    min_sigma_per_second: JustifiedFloat
    max_single_update_abs_log_return: JustifiedFloat
    reset_alpha: JustifiedFloat
    reset_beta_multiplier: JustifiedFloat


class KyleConfig(BaseModel):
    halflife_seconds: JustifiedFloat
    prior_mean: JustifiedFloat
    prior_variance: JustifiedFloat
    impact_scale: JustifiedFloat
    observation_variance: JustifiedFloat
    stale_revert_seconds: JustifiedFloat
    consensus_window_seconds: JustifiedFloat
    consensus_all_multiplier: JustifiedFloat
    consensus_one_multiplier: JustifiedFloat


class PredictiveConfig(BaseModel):
    credible_interval_mass: JustifiedFloat
    input_smoothing_halflife_seconds: JustifiedFloat
    expiry_epsilon_seconds: JustifiedFloat
    quadrature_points: JustifiedInt
    max_sigma_draws_multiplier: JustifiedFloat


class BayesFactorConfig(BaseModel):
    commit_threshold: JustifiedFloat
    reversal_threshold: JustifiedFloat
    catastrophic_threshold: JustifiedFloat
    min_evidence_ticks: JustifiedInt
    epsilon_probability: JustifiedFloat

    @model_validator(mode="after")
    def _validate_order(self) -> BayesFactorConfig:
        if self.reversal_threshold.value <= self.commit_threshold.value:
            raise ConfigError("bf reversal threshold must exceed commit threshold")
        if self.catastrophic_threshold.value <= self.reversal_threshold.value:
            raise ConfigError("bf catastrophic threshold must exceed reversal threshold")
        return self


class BocpdConfig(BaseModel):
    hazard_lambda_seconds: JustifiedFloat
    max_run_length: JustifiedInt
    changepoint_window_seconds: JustifiedInt
    threshold: JustifiedFloat
    predictive_variance_floor: JustifiedFloat
    prior_mean: JustifiedFloat
    prior_kappa: JustifiedFloat
    prior_alpha: JustifiedFloat
    prior_beta: JustifiedFloat


class RiskConfig(BaseModel):
    min_active_exchanges: JustifiedInt
    full_size_active_exchanges: JustifiedInt
    min_entry_time_seconds: JustifiedFloat
    max_probability_ci_width: JustifiedFloat
    near_coinflip_width: JustifiedFloat
    elevated_changepoint_probability: JustifiedFloat
    max_spread_bps: JustifiedFloat
    min_usdc: JustifiedFloat
    max_usdc: JustifiedFloat
    fractional_kelly: JustifiedFloat
    balance_buffer_usdc: JustifiedFloat


class ExecutionConfig(BaseModel):
    entry_threshold: JustifiedFloat
    max_slippage_bps: JustifiedFloat
    order_timeout_seconds: JustifiedFloat
    taker_fee_bps: JustifiedFloat
    maker_fee_bps: JustifiedFloat
    post_only: JustifiedBool
    builder_code: str | None = None


class RoundConfig(BaseModel):
    length_seconds: JustifiedInt
    ptb_confirmation_max_lag_seconds: JustifiedFloat
    tie_winner: Literal["UP", "DOWN"]
    symbol: str
    quote: str
    rtds_symbol: str


class PolymarketConfig(BaseModel):
    private_key_env: str
    wallet_env: str | None = None
    api_key_env: str | None = None
    up_token_id: str | None = None
    down_token_id: str | None = None
    market_id: str | None = None
    condition_id: str | None = None


class LoggingConfig(BaseModel):
    level: str = "INFO"
    file: str = "logs/bot.log"


class BotConfig(BaseModel):
    round: RoundConfig
    websocket: WebSocketConfig
    exchanges: list[ExchangeConfig]
    kalman: KalmanConfig
    volatility: VolatilityConfig
    kyle: KyleConfig
    predictive: PredictiveConfig
    bayes_factor: BayesFactorConfig
    bocpd: BocpdConfig
    risk: RiskConfig
    execution: ExecutionConfig
    polymarket: PolymarketConfig
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    @model_validator(mode="after")
    def _validate_exchanges(self) -> BotConfig:
        names = [exchange.name for exchange in self.exchanges if exchange.enabled]
        if sorted(names) != ["binance", "bybit", "okx"]:
            raise ConfigError("enabled exchanges must be exactly binance, bybit, and okx")
        return self


def load_config(path: str | Path) -> BotConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ConfigError("config root must be a mapping")
    return BotConfig.model_validate(raw)


def justified_values(model: BaseModel) -> dict[str, Any]:
    """Return a plain dict with Justified* objects collapsed to their values."""
    def convert(value: Any) -> Any:
        if isinstance(value, JustifiedFloat | JustifiedInt | JustifiedBool):
            return value.value
        if isinstance(value, BaseModel):
            return {k: convert(v) for k, v in value.__dict__.items()}
        if isinstance(value, list):
            return [convert(item) for item in value]
        if isinstance(value, dict):
            return {k: convert(v) for k, v in value.items()}
        return value

    return convert(model)
