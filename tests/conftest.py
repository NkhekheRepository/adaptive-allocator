"""Pytest configuration and fixtures."""

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


@pytest.fixture
def symbols():
    return ["BTCUSDT", "ETHUSDT", "BNBUSDT"]


@pytest.fixture
def mock_config():
    from adaptive_allocator.config import RiskProfile, ExchangeConfig, SymbolConfig, LayerConfig

    class MockRisk:
        max_leverage = 2.0
        risk_aversion = 1.5
        max_drawdown = 0.20
        max_per_asset = 0.20
        min_per_asset = -0.20
        tcost_lambda = 0.001
        impact_regularization = 0.0005
        cooldown_seconds = 30
        belief_decay_alpha = 0.85
        regime_hysteresis_ticks = 5
        min_real_trades = 100
        synthetic_confidence_start = 0.9
        synthetic_confidence_end = 0.5
        max_exposure_synthetic = 0.05
        max_exposure_real = 0.20

    class MockLayer:
        kalman_process_noise_base = 0.0001
        kalman_obs_noise_base = 0.0005
        num_particles = 128
        resampling_threshold = 0.5
        stability_threshold_high = 0.80
        stability_threshold_low = 0.50
        order_imbalance_depth = 5
        spread_window_ticks = 20
        hidden_states = 4
        hmm_window_ticks = 500
        manifold_dim = 8
        calibration_method = "isotonic"
        recalibrate_every = 500
        solver = "CLARABEL"
        fallback_solver = "SCS"
        planning_horizon = 3
        decision_interval_seconds = 60
        execution_poll_seconds = 2
        max_stale_age_seconds = 30
        max_retries = 5

    class MockConfig:
        risk = MockRisk()
        exchange = ExchangeConfig()
        symbols = [SymbolConfig(name="BTCUSDT", tier=1, priority=1)]
        layer = MockLayer()

    return MockConfig()
