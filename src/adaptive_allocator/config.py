"""Configuration loader for the adaptive allocator system."""

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

CONFIG_DIR = Path(__file__).parent.parent.parent / "config"


@dataclass
class RiskProfile:
    name: str = "moderate"
    max_leverage: float = 2.0
    long_only: bool = False
    risk_aversion: float = 1.5
    max_drawdown: float = 0.20
    risk_of_ruin_epsilon: float = 0.01
    VaR_confidence: float = 0.95
    max_per_asset: float = 0.20
    min_per_asset: float = -0.20
    liquidity_capacity_frac: float = 0.05
    tcost_lambda: float = 0.001
    impact_regularization: float = 0.0005
    cooldown_seconds: int = 30
    belief_decay_alpha: float = 0.85
    regime_hysteresis_ticks: int = 5
    min_real_trades: int = 100
    synthetic_confidence_start: float = 0.9
    synthetic_confidence_end: float = 0.5
    max_exposure_synthetic: float = 0.05
    max_exposure_real: float = 0.20


@dataclass
class ExchangeConfig:
    name: str = "binance"
    ws_url: str = "wss://stream.btestnet.com:9443/ws"
    rest_url: str = "https://testnet.binance.vision/api/v3"
    api_key: str = ""
    api_secret: str = ""
    default_mode: Literal["testnet", "mainnet"] = "testnet"


@dataclass
class SymbolConfig:
    name: str
    tier: int
    priority: int


@dataclass
class LayerConfig:
    kalman_process_noise_base: float = 0.0001
    kalman_obs_noise_base: float = 0.0005
    num_particles: int = 512
    resampling_threshold: float = 0.5
    stability_threshold_high: float = 0.80
    stability_threshold_low: float = 0.50
    order_imbalance_depth: int = 5
    spread_window_ticks: int = 20
    hidden_states: int = 4
    hmm_window_ticks: int = 500
    manifold_dim: int = 8
    calibration_method: Literal["isotonic", "platt"] = "isotonic"
    recalibrate_every: int = 500
    solver: str = "CLARABEL"
    fallback_solver: str = "SCS"
    planning_horizon: int = 3
    decision_interval_seconds: int = 60
    execution_poll_seconds: int = 2
    max_stale_age_seconds: int = 30
    max_retries: int = 5


@dataclass
class FuturesConfig:
    enabled: bool = False
    mode: Literal["testnet", "mainnet"] = "testnet"
    initial_capital_usdt: float = 100.0
    decision_interval: int = 60
    execution_poll_interval: int = 2
    rest_url: str = "https://demo-fapi.binance.com"
    ws_market_url: str = "wss://fstream.binance.com/market"
    ws_private_url: str = "wss://fstream.binance.com/private"
    api_key: str = ""
    api_secret: str = ""
    leverage: int = 20
    max_position_notional: float = 20.0
    max_portfolio_notional: float = 20.0
    stop_loss_dollar: float = 2.0
    take_profit_dollar: float = 4.0
    min_notional: float = 5.0
    max_positions: int = 2
    liquidation_buffer: float = 0.50
    emergency_stop_pnl: float = -20.0
    max_drawdown_pct: float = 0.05
    auto_resume: bool = True
    cooldown_hours: int = 12
    symbol_leverage: dict[str, int] = field(default_factory=dict)
    entry_order_type: str = "MARKET"
    exit_order_type: str = "LIMIT"
    balance_fetch_timeout: int = 3
    position_fetch_timeout: int = 3
    order_timeout: int = 5
    max_retries: int = 3

    def get_rest_url(self) -> str:
        return self.rest_url

    def get_ws_private_url(self) -> str:
        return self.ws_private_url


class Config:
    def __init__(self, config_dir: Path | None = None):
        self.config_dir = config_dir or CONFIG_DIR
        self.risk = self._load_risk()
        self.exchange = self._load_exchange()
        self.symbols = self._load_symbols()
        self.layer = self._load_layers()
        self.futures = self._load_futures()

    def _load_risk(self) -> RiskProfile:
        try:
            with open(self.config_dir / "risk.toml", "rb") as f:
                data = tomllib.load(f)
            p = data.get("profile", {})
            lr = p.get("leverage", {})
            r = p.get("risk", {})
            e = p.get("exposure", {})
            tc = p.get("transaction_cost", {})
            d = p.get("dampening", {})
            b = p.get("bootstrap", {})
            return RiskProfile(
                name=p.get("name", "moderate"),
                max_leverage=lr.get("max_leverage", 2.0),
                long_only=lr.get("long_only", False),
                risk_aversion=r.get("risk_aversion", 1.5),
                max_drawdown=r.get("max_drawdown", 0.20),
                risk_of_ruin_epsilon=r.get("risk_of_ruin_epsilon", 0.01),
                VaR_confidence=r.get("VaR_confidence", 0.95),
                max_per_asset=e.get("max_per_asset", 0.20),
                min_per_asset=e.get("min_per_asset", -0.20),
                liquidity_capacity_frac=e.get("liquidity_capacity_frac", 0.05),
                tcost_lambda=tc.get("tcost_lambda", 0.001),
                impact_regularization=tc.get("impact_regularization", 0.0005),
                cooldown_seconds=d.get("cooldown_seconds", 30),
                belief_decay_alpha=d.get("belief_decay_alpha", 0.85),
                regime_hysteresis_ticks=d.get("regime_hysteresis_ticks", 5),
                min_real_trades=b.get("min_real_trades", 100),
                synthetic_confidence_start=b.get("synthetic_confidence_start", 0.9),
                synthetic_confidence_end=b.get("synthetic_confidence_end", 0.5),
                max_exposure_synthetic=b.get("max_exposure_synthetic", 0.05),
                max_exposure_real=b.get("max_exposure_real", 0.20),
            )
        except FileNotFoundError:
            return RiskProfile()

    def _load_exchange(self) -> ExchangeConfig:
        try:
            with open(self.config_dir / "exchanges.toml", "rb") as f:
                data = tomllib.load(f)
            ex = data["exchange"]
            mode = ex.get("modes", {})
            default = mode.get("default", "testnet")
            if default == "mainnet":
                cfg = ex.get("mainnet", ex.get("testnet", {}))
            else:
                cfg = ex.get("testnet", {})
            return ExchangeConfig(
                name=ex.get("name", "binance"),
                ws_url=cfg.get("ws_url", "wss://stream.btestnet.com:9443/ws"),
                rest_url=cfg.get("rest_url", "https://testnet.binance.vision/api/v3"),
                api_key=cfg.get("api_key", ""),
                api_secret=cfg.get("api_secret", ""),
                default_mode=default,
            )
        except FileNotFoundError:
            return ExchangeConfig()

    def _load_symbols(self) -> list[SymbolConfig]:
        try:
            with open(self.config_dir / "symbols.toml", "rb") as f:
                data = tomllib.load(f)
            return [
                SymbolConfig(name=s["name"], tier=s["tier"], priority=s["priority"])
                for s in data.get("symbol", [])
            ]
        except FileNotFoundError:
            return [
                SymbolConfig(name="BTCUSDT", tier=1, priority=1),
                SymbolConfig(name="ETHUSDT", tier=1, priority=2),
                SymbolConfig(name="BNBUSDT", tier=2, priority=3),
                SymbolConfig(name="SOLUSDT", tier=2, priority=4),
                SymbolConfig(name="XRPUSDT", tier=2, priority=5),
                SymbolConfig(name="ADAUSDT", tier=2, priority=6),
                SymbolConfig(name="DOGEUSDT", tier=3, priority=7),
                SymbolConfig(name="AVAXUSDT", tier=3, priority=8),
                SymbolConfig(name="DOTUSDT", tier=3, priority=9),
                SymbolConfig(name="MATICUSDT", tier=3, priority=10),
            ]

    def _load_layers(self) -> LayerConfig:
        try:
            with open(self.config_dir / "layers.toml", "rb") as f:
                data = tomllib.load(f)
            l2 = data.get("l2_filter", {})
            l3 = data.get("l3_features", {})
            l4 = data.get("l4_regime", {})
            l5 = data.get("l5_calibration", {})
            l6 = data.get("l6_optimization", {})
            l7 = data.get("l7_execution", {})
            l10 = data.get("l10_loop", {})
            return LayerConfig(
                kalman_process_noise_base=l2.get("kalman_process_noise_base", 0.0001),
                kalman_obs_noise_base=l2.get("kalman_obs_noise_base", 0.0005),
                num_particles=l2.get("particle", {}).get("num_particles", 512),
                resampling_threshold=l2.get("particle", {}).get("resampling_threshold", 0.5),
                stability_threshold_high=l2.get("hybrid", {}).get("stability_threshold_high", 0.80),
                stability_threshold_low=l2.get("hybrid", {}).get("stability_threshold_low", 0.50),
                order_imbalance_depth=l3.get("order_imbalance_depth", 5),
                spread_window_ticks=l3.get("spread_window_ticks", 20),
                hidden_states=l4.get("hidden_states", 4),
                hmm_window_ticks=l4.get("hmm_window_ticks", 500),
                manifold_dim=l4.get("manifold_dim", 8),
                calibration_method=l5.get("method", "isotonic"),
                recalibrate_every=l5.get("recalibrate_every", 500),
                solver=l6.get("solver", "CLARABEL"),
                fallback_solver=l6.get("fallback_solver", "SCS"),
                planning_horizon=l6.get("planning_horizon", 3),
                decision_interval_seconds=l10.get("decision_interval_seconds", 60),
                execution_poll_seconds=l10.get("execution_poll_seconds", 2),
                max_stale_age_seconds=l7.get("max_stale_age_seconds", 30),
                max_retries=l7.get("max_retries", 5),
            )
        except FileNotFoundError:
            return LayerConfig()

    def _load_futures(self) -> FuturesConfig:
        try:
            with open(self.config_dir / "exchanges.toml", "rb") as f:
                data = tomllib.load(f)
            fcfg = data.get("futures", {})
            mode = fcfg.get("mode", "testnet")
            risk = fcfg.get("futures.risk", fcfg.get("risk", {}))
            syms = fcfg.get("futures.symbols", fcfg.get("symbols", {}))
            order_types = fcfg.get("futures.order_types", fcfg.get("order_types", {}))
            timeouts = fcfg.get("futures.timeouts", fcfg.get("timeouts", {}))
            mode_cfg = fcfg.get(f"{mode}", {})

            return FuturesConfig(
                enabled=fcfg.get("enabled", False),
                mode=mode,
                initial_capital_usdt=float(fcfg.get("initial_capital_usdt", 100.0)),
                rest_url=mode_cfg.get("rest_url", "https://demo-fapi.binance.com"),
                ws_market_url=mode_cfg.get("ws_market_url", "wss://fstream.binance.com/market"),
                ws_private_url=mode_cfg.get("ws_private_url", "wss://fstream.binance.com/private"),
                api_key=mode_cfg.get("api_key", ""),
                api_secret=mode_cfg.get("api_secret", ""),
                leverage=int(risk.get("leverage", 20)),
                max_position_notional=float(risk.get("max_position_notional", 20.0)),
                max_portfolio_notional=float(risk.get("max_portfolio_notional", 20.0)),
                stop_loss_dollar=float(risk.get("stop_loss_dollar", 2.0)),
                take_profit_dollar=float(risk.get("take_profit_dollar", 4.0)),
                min_notional=float(risk.get("min_notional", 5.0)),
                max_positions=int(risk.get("max_positions", 2)),
                liquidation_buffer=float(risk.get("liquidation_buffer", 0.50)),
                emergency_stop_pnl=float(risk.get("emergency_stop_pnl", -20.0)),
                max_drawdown_pct=float(risk.get("max_drawdown_pct", 0.05)),
                auto_resume=risk.get("auto_resume", True),
                cooldown_hours=int(risk.get("cooldown_hours", 12)),
                symbol_leverage={k: int(v) for k, v in syms.items()},
                entry_order_type=order_types.get("entry", "MARKET"),
                exit_order_type=order_types.get("exit", "LIMIT"),
                balance_fetch_timeout=int(timeouts.get("balance_fetch_seconds", 3)),
                position_fetch_timeout=int(timeouts.get("position_fetch_seconds", 3)),
                order_timeout=int(timeouts.get("order_timeout_seconds", 5)),
                max_retries=int(timeouts.get("max_retries", 3)),
            )
        except (FileNotFoundError, tomllib.TOMLDecodeError):
            return FuturesConfig()


CONFIG = Config()
