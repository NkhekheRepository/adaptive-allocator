"""Test suite for the adaptive allocator POMDP system."""

import pytest
import numpy as np
from datetime import datetime

import sys
sys.path.insert(0, "src")


class TestKalmanFilter:
    def test_kalman_create(self):
        from adaptive_allocator.layers.l2_state_estimation.kalman_filter import KalmanFilter

        kf = KalmanFilter.create(n_assets=2, process_noise=1e-4, obs_noise=5e-4)
        assert kf.n_assets == 2
        assert kf.mu.shape[0] == 4
        assert kf.F.shape == (4, 4)
        assert kf.P.shape == (4, 4)

    def test_kalman_predict(self):
        from adaptive_allocator.layers.l2_state_estimation.kalman_filter import KalmanFilter

        kf = KalmanFilter.create(n_assets=2)
        mu_pred, P_pred = kf.predict()
        assert mu_pred.shape[0] == 4
        assert P_pred.shape == (4, 4)

    def test_kalman_step(self):
        from adaptive_allocator.layers.l2_state_estimation.kalman_filter import KalmanFilter

        kf = KalmanFilter.create(n_assets=2)
        obs = np.array([100.0, 10.0])
        mu, v, cov = kf.step(obs)
        assert mu.shape[0] == 2
        assert v.shape[0] == 2


class TestRBPFilter:
    def test_rbp_create(self):
        from adaptive_allocator.layers.l2_state_estimation.kalman_filter import RBPFilter

        rbp = RBPFilter.create(n_assets=2, n_particles=128)
        assert rbp.kalman.n_assets == 2
        assert rbp.particle.n_particles == 128

    def test_rbp_step(self):
        from adaptive_allocator.layers.l2_state_estimation.kalman_filter import RBPFilter

        rbp = RBPFilter.create(n_assets=2, n_particles=128)
        obs = np.array([100.0, 10.0])
        regime_likes = np.array([0.4, 0.3, 0.2, 0.1])
        mean, cov = rbp.step(obs, regime_likes)
        assert mean.shape[0] == 4
        assert np.allclose(mean.sum(), 1.0, atol=0.01)


class TestHybridFilter:
    def test_hybrid_create(self):
        from adaptive_allocator.layers.l2_state_estimation.kalman_filter import HybridFilter

        hf = HybridFilter.create(n_assets=2)
        assert hf.rbp is not None
        assert hf.volatility is not None

    def test_hybrid_step(self):
        from adaptive_allocator.layers.l2_state_estimation.kalman_filter import HybridFilter

        hf = HybridFilter.create(n_assets=2)
        obs = np.array([100.0, 10.0])
        regime_likes = np.array([0.4, 0.3, 0.2, 0.1])
        returns = np.array([0.01, -0.005])
        state = hf.step(obs, regime_likes, returns)
        assert state.mu.shape[0] == 2
        assert state.v.shape[0] == 2


class TestMicrostructureFeatures:
    def test_feature_engine_create(self):
        from adaptive_allocator.layers.l3_microstructure.feature_engine import MicrostructureFeatureEngine

        symbols = ["BTCUSDT", "ETHUSDT"]
        engine = MicrostructureFeatureEngine.create(symbols=symbols)
        assert engine.n_assets == 2

    def test_depth_decay_fit(self):
        from adaptive_allocator.layers.l3_microstructure.feature_engine import MicrostructureFeatureEngine
        from adaptive_allocator.core.types import OrderBookLevel, OrderBookSnapshot

        engine = MicrostructureFeatureEngine.create(symbols=["BTCUSDT"])
        book = OrderBookSnapshot(
            symbol="BTCUSDT",
            bids=[OrderBookLevel(price=100.0 - i * 0.01, quantity=10.0 * (0.9 ** i)) for i in range(10)],
            asks=[OrderBookLevel(price=100.0 + i * 0.01, quantity=10.0 * (0.9 ** i)) for i in range(10)],
        )
        from adaptive_allocator.layers.l2_state_estimation.kalman_filter import LatentState
        import numpy as np

        latent = LatentState(
            timestamp=datetime.utcnow(),
            mu=np.array([100.0]),
            v=np.array([0.0]),
            sigma=np.array([0.02]),
            regime_probs=np.array([0.25, 0.25, 0.25, 0.25]),
            filter_cov=np.eye(1) * 0.01,
            obs_noise_R=np.array([0.0005]),
            volatility_state=np.array([0.02]),
        )
        features = engine.extract({}, {}, latent)
        assert features.obi.shape[0] == 1


class TestHMMRegime:
    def test_hmm_create(self):
        from adaptive_allocator.layers.l4_regime.hmm_regime import HMMRegimeModel

        hmm = HMMRegimeModel.create(n_states=4, window_size=500)
        assert hmm.n_states == 4
        assert not hmm.fitted

    def test_hmm_online_update_uniform(self):
        from adaptive_allocator.layers.l4_regime.hmm_regime import HMMRegimeModel

        hmm = HMMRegimeModel.create(n_states=4)
        features = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        probs = hmm.update(features)
        assert probs.shape[0] == 4
        assert abs(probs.sum() - 1.0) < 0.01

    def test_changepoint_detection(self):
        from adaptive_allocator.layers.l4_regime.hmm_regime import ChangepointDetector

        det = ChangepointDetector.create(n_assets=2)
        errors = np.array([0.1, -0.05])
        cusum_pos, cusum_neg = det.update(errors)
        assert cusum_pos.shape[0] == 2

    def test_regime_manifold(self):
        from adaptive_allocator.layers.l4_regime.hmm_regime import RegimeManifold

        manifold = RegimeManifold.create(n_components=4)
        features = np.array([0.5, 0.3, 0.2, 0.4, 0.1, 0.6])
        embedding = manifold.embed(features)
        assert embedding.shape[0] == 4


class TestCalibration:
    def test_calibration_engine_create(self):
        from adaptive_allocator.layers.l5_calibration.calibration_engine import CalibrationEngine

        ce = CalibrationEngine.create(method="isotonic")
        assert ce.method == "isotonic"
        assert not ce.calibrated

    def test_calibration_log_outcome(self):
        from adaptive_allocator.layers.l5_calibration.calibration_engine import CalibrationEngine
        from adaptive_allocator.core.types import FeatureVector

        ce = CalibrationEngine.create(recalibrate_every=50)
        features = FeatureVector(
            timestamp=datetime.utcnow(),
            obi=np.array([0.5, 0.3]),
            spread_vol=np.array([0.001, 0.002]),
            intensity=np.array([10.0, 5.0]),
            depth_decay=np.array([0.1, 0.2]),
            pressure=np.array([0.0, 0.0]),
            vol_adjusted_spread=np.array([0.1, 0.1]),
            queue_urgency=np.array([1.0, 2.0]),
        )
        for i in range(60):
            ce.log_outcome(features, regime=0, outcome=(i % 2 == 0))

        assert ce.data_version >= 1

    def test_brier_tracker(self):
        from adaptive_allocator.layers.l5_calibration.calibration_engine import BrierTracker

        brier = BrierTracker.create(baseline=0.25)
        brier.update(1.0, 0.8)
        brier.update(0.0, 0.2)
        assert brier.score() > 0


class TestOptimizer:
    def test_covariance_model_ledoit_wolf(self):
        from adaptive_allocator.layers.l6_optimization.constrained_optimizer import CovarianceModel

        cov_model = CovarianceModel.create(n_assets=2)
        returns = np.random.randn(50, 2) * 0.02
        for r in returns:
            cov_model.update(r, regime=0)

        Sigma = cov_model.regime_covariance(np.ones(4) / 4)
        assert Sigma.shape == (2, 2)
        eigvals = np.linalg.eigvalsh(Sigma)
        assert all(ev >= -1e-6 for ev in eigvals), "Covariance must be PSD"

    def test_covariance_psd_projection(self):
        from adaptive_allocator.layers.l6_optimization.constrained_optimizer import CovarianceModel

        cov_model = CovarianceModel.create(n_assets=3)
        returns = np.random.randn(30, 3) * 0.01
        for r in returns:
            cov_model.update(r, 0)

        Sigma = cov_model.regime_covariance(np.ones(4) / 4)
        eigvals = np.linalg.eigvalsh(Sigma)
        assert all(ev > -1e-6 for ev in eigvals), "PSD projection failed"


class TestDampening:
    def test_cooldown_mechanism(self):
        from adaptive_allocator.layers.l7_execution.execution_engine import DampeningEngine
        from adaptive_allocator.core.types import AllocationVector
        from datetime import datetime

        damp = DampeningEngine.create(cooldown_seconds=30)
        alloc = AllocationVector(
            timestamp=datetime.utcnow(),
            symbols=["BTCUSDT", "ETHUSDT"],
            weights=np.array([0.1, -0.05]),
            confidence=0.7,
            regime=0,
            expected_return=np.array([0.001, 0.0005]),
            expected_risk=0.02,
        )
        damp.last_trade_ts["BTCUSDT"] = 1000.0
        result = damp.apply(alloc, regime=0, regime_confidence=0.7, current_time=1005.0)
        assert result.weights[0] == 0.0

    def test_regime_hysteresis(self):
        from adaptive_allocator.layers.l7_execution.execution_engine import DampeningEngine
        from adaptive_allocator.core.types import AllocationVector
        from datetime import datetime

        damp = DampeningEngine.create(regime_hysteresis_ticks=5)
        alloc = AllocationVector(
            timestamp=datetime.utcnow(),
            symbols=["BTCUSDT"],
            weights=np.array([0.10]),
            confidence=0.7,
            regime=2,
            expected_return=np.array([0.001]),
            expected_risk=0.02,
        )
        for r in [0, 1, 2, 3, 4]:
            damp.regime_history.append(r)
        result = damp.apply(alloc, regime=2, regime_confidence=0.7, current_time=2000.0)
        assert abs(result.weights[0]) <= abs(alloc.weights[0])


class TestBootstrapManager:
    def test_bootstrap_phases(self):
        from adaptive_allocator.core.types import BootstrapManager, BootstrapPhase

        bm = BootstrapManager(min_real_trades=100)
        assert bm.phase == BootstrapPhase.SYNTHETIC

        for i in range(50):
            bm.add_real_trade()
        assert bm.phase == BootstrapPhase.TRANSITIONING

        for i in range(50):
            bm.add_real_trade()
        assert bm.phase == BootstrapPhase.REAL

    def test_synthetic_confidence_degradation(self):
        from adaptive_allocator.core.types import BootstrapManager

        bm = BootstrapManager(
            min_real_trades=100,
            synthetic_confidence_start=0.9,
            synthetic_confidence_end=0.5,
        )
        assert abs(bm.synthetic_confidence() - 0.9) < 0.01

        for i in range(100):
            bm.add_synthetic_trade()
        conf = bm.synthetic_confidence()
        assert conf <= 0.9 and conf >= 0.5


class TestOrderTracker:
    def test_net_position_all(self):
        from adaptive_allocator.core.loop_controller import OrderTracker
        from adaptive_allocator.core.types import Order, OrderSide, OrderStatus
        from datetime import datetime
        import asyncio

        ot = OrderTracker()
        order = Order(
            client_order_id="test_1",
            exchange_order_id="ex_1",
            symbol="BTCUSDT",
            side=OrderSide.BUY,
            order_type=OrderStatus.OPEN,
            status=OrderStatus.OPEN,
            requested_qty=1.0,
            filled_qty=0.0,
            remaining_qty=1.0,
            avg_fill_price=0.0,
            prices=[],
            submitted_at=datetime.utcnow(),
            last_update=datetime.utcnow(),
            fill_events=[],
        )

        asyncio.run(ot.submit(order))
        positions = ot.net_position_all(["BTCUSDT"])
        assert positions[0] == 1.0

    def test_stale_order_detection(self):
        from adaptive_allocator.core.loop_controller import OrderTracker
        from adaptive_allocator.core.types import Order, OrderSide, OrderStatus
        from datetime import datetime
        import asyncio
        import time

        ot = OrderTracker()
        order = Order(
            client_order_id="stale_1",
            exchange_order_id="ex_1",
            symbol="BTCUSDT",
            side=OrderSide.BUY,
            order_type=OrderStatus.OPEN,
            status=OrderStatus.OPEN,
            requested_qty=1.0,
            filled_qty=0.0,
            remaining_qty=1.0,
            avg_fill_price=0.0,
            prices=[],
            submitted_at=datetime.utcnow(),
            last_update=datetime.utcnow(),
            fill_events=[],
        )

        asyncio.run(ot.submit(order))
        stale = ot.stale_orders(max_age_seconds=30)
        assert len(stale) == 0

        order.last_update = datetime.utcnow()
        order.last_update = datetime.fromtimestamp(0)
        stale = ot.stale_orders(max_age_seconds=30)
        assert "stale_1" in stale


class TestDriftDetector:
    def test_adwin_change_detection(self):
        from adaptive_allocator.layers.l9_learning.drift_detector import ADWIN

        adwin = ADWIN.create(width=30, delta=0.05)
        for i in range(30):
            adwin.update(0.01)
        assert not adwin.update(0.1)
        assert adwin.window[-1] == 0.1

    def test_embedding_drift(self):
        from adaptive_allocator.layers.l9_learning.drift_detector import EmbeddingDriftDetector

        detector = EmbeddingDriftDetector.create(n_components=2, buffer_size=30, shift_sigma_threshold=1.0)
        base = np.array([0.5, 0.3, 0.2, 0.4, 0.1, 0.6])
        for _ in range(40):
            noise = np.random.randn(6) * 0.01
            detector.update(base + noise)

        shifted = base + np.array([5.0, 5.0, 5.0, 5.0, 5.0, 5.0])
        detected = detector.update(shifted)
        assert detected is True or detector.should_alert() is True


class TestFeedbackLoop:
    def test_belief_update_decay(self):
        from adaptive_allocator.layers.l8_feedback.impact_feedback import BeliefUpdater
        from adaptive_allocator.core.types import BeliefState, RealizedExecution

        updater = BeliefUpdater.create(belief_decay_alpha=0.85)
        state = BeliefState(
            mu_mean=np.array([100.0]),
            mu_cov=np.eye(1) * 0.01,
            v_mean=np.array([0.0]),
            v_cov=np.eye(1) * 0.001,
            sigma=np.array([0.02]),
            regime_probs=np.array([0.4, 0.3, 0.2, 0.1]),
            regime_embedding=np.zeros(8),
            regime_stability=0.7,
            entropy=0.5,
        )
        exec_sim = RealizedExecution(
            requested_qty=1.0,
            realized_qty=0.8,
            avg_fill_price=100.0,
            slippage=0.01,
            fill_time=datetime.utcnow(),
            execution_latency_ms=50.0,
            adverse_selection_flag=False,
            dampened=False,
        )
        new_state = updater.update(state, exec_sim, expected_return=0.002)
        assert new_state.entropy <= state.entropy + 0.1

    def test_impact_injection(self):
        from adaptive_allocator.layers.l8_feedback.impact_feedback import ImpactFeedback
        from adaptive_allocator.core.types import LatentState, FillEvent, OrderSide
        from datetime import datetime

        impact = ImpactFeedback.create()
        latent = LatentState(
            timestamp=datetime.utcnow(),
            mu=np.array([100.0]),
            v=np.array([0.0]),
            sigma=np.array([0.02]),
            regime_probs=np.array([0.25, 0.25, 0.25, 0.25]),
            filter_cov=np.eye(1) * 0.01,
            obs_noise_R=np.array([0.0005]),
            volatility_state=np.array([0.02]),
        )
        fill = FillEvent(
            client_order_id="test",
            symbol="BTCUSDT",
            side=OrderSide.BUY,
            qty=1.0,
            price=100.1,
        )
        updated = impact.inject_into_kalman(latent, fill, 0, 1.0)
        assert updated.mu[0] != 100.0


class TestReplayEngine:
    def test_replay_load_json(self):
        from adaptive_allocator.infrastructure.observability import ReplayEngine
        import tempfile

        engine = ReplayEngine.create()
        data = [{"timestamp": "2025-01-01", "price": 100.0}, {"timestamp": "2025-01-02", "price": 101.0}]
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            import json
            json.dump(data, f)
            path = f.name

        loaded = engine.load_json(path)
        assert loaded is True
        assert len(engine.source_data) == 2
        assert engine.source_data[0]["price"] == 100.0
