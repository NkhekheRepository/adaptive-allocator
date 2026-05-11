"""L5: Calibration engine with isotonic regression + Platt scaling + uncertainty decomposition."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, Optional

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV

from ...core.types import CalibratedEdge, FeatureVector, RegimeType


@dataclass
class UncertaintyDecomposition:
    epistemic: np.ndarray
    aleatoric: np.ndarray
    regime_stability: float
    signal_agreement: float
    liquidity_quality: float

    def total(self) -> np.ndarray:
        return self.epistemic + self.aleatoric

    def confidence_weight(self) -> float:
        return float(1.0 - np.clip(self.regime_stability * self.signal_agreement * self.liquidity_quality, 0, 1))


@dataclass
class BrierTracker:
    scores: list[float] = field(default_factory=list)
    baseline: float = 0.25
    degradation_threshold: float = 0.30
    window: int = 100

    @classmethod
    def create(cls, baseline: float = 0.25, window: int = 100):
        return cls(scores=[], baseline=baseline, degradation_threshold=0.30, window=window)

    def update(self, prob_true: float, prob_pred: float):
        brier = (prob_pred - prob_true) ** 2
        self.scores.append(brier)
        if len(self.scores) > self.window:
            self.scores.pop(0)

    def score(self) -> float:
        if not self.scores:
            return self.baseline
        return float(np.mean(self.scores))

    def should_refit(self) -> bool:
        current = self.score()
        return current > self.baseline * (1 + self.degradation_threshold)

    def reset_baseline(self):
        if len(self.scores) >= self.window:
            self.baseline = float(np.mean(self.scores))


@dataclass
class CalibrationEngine:
    model: Optional[IsotonicRegression]
    platt_model: Optional[LogisticRegression]
    method: Literal["isotonic", "platt"]
    source: Literal["synthetic", "real"]
    data_version: int = 0
    features_buffer: list[np.ndarray] = field(default_factory=list)
    outcomes_buffer: list[int] = field(default_factory=list)
    recalibrate_every: int = 500
    calibration_window: int = 500
    calibrated: bool = False
    brier: BrierTracker = field(default_factory=BrierTracker)

    @classmethod
    def create(cls, method: Literal["isotonic", "platt"] = "isotonic", recalibrate_every: int = 500):
        return cls(model=None, platt_model=None, method=method, source="synthetic", recalibrate_every=recalibrate_every)

    def _feature_vector_to_scalar(self, features: FeatureVector, regime: int) -> float:
        combined = np.concatenate([
            features.obi,
            features.spread_vol,
            features.intensity,
            features.depth_decay,
            [float(regime) / 4.0],
        ])
        return float(np.dot(combined, np.ones(len(combined)) / len(combined)))

    def calibrate(
        self,
        features: FeatureVector,
        regime: int,
        regime_stability: float,
        regime_probs: np.ndarray,
        regime_embedding: np.ndarray,
    ) -> CalibratedEdge:
        feat_val = self._feature_vector_to_scalar(features, regime)
        unc = UncertaintyDecomposition(
            epistemic=np.ones(len(features.obi)) * 0.1,
            aleatoric=features.spread_vol,
            regime_stability=regime_stability,
            signal_agreement=self._signal_agreement(features),
            liquidity_quality=1.0 / (1.0 + features.depth_decay.mean()),
        )

        if not self.calibrated:
            p_edge = unc.confidence_weight() * 0.5 + 0.5
        else:
            try:
                p_edge = max(0.01, min(0.99, self.model.predict([[feat_val]])[0]))
            except Exception:
                p_edge = 0.5

        ci_width = unc.total().mean() * 2
        ci_lower = max(0.01, p_edge - ci_width)
        ci_upper = min(0.99, p_edge + ci_width)

        return CalibratedEdge(
            symbol="",
            p_edge=p_edge,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            source=self.source,
            data_version=self.data_version,
            brier_score=self.brier.score(),
        )

    def log_outcome(self, features: FeatureVector, regime: int, outcome: bool):
        feat_val = self._feature_vector_to_scalar(features, regime)
        self.features_buffer.append(np.array([feat_val]))
        self.outcomes_buffer.append(int(outcome))
        if len(self.features_buffer) > self.calibration_window:
            self.features_buffer.pop(0)
            self.outcomes_buffer.pop(0)
        self.brier.update(float(outcome), feat_val)

        if len(self.features_buffer) >= self.recalibrate_every:
            self.refit()

    def refit(self):
        if len(self.features_buffer) < 50:
            return
        X = np.array(self.features_buffer)
        y = np.array(self.outcomes_buffer)

        if self.method == "isotonic":
            self.model = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip")
            try:
                self.model.fit(X.ravel(), y)
                self.calibrated = True
            except Exception:
                pass
        else:
            self.platt_model = LogisticRegression()
            try:
                self.platt_model.fit(X, y)
                self.calibrated = True
            except Exception:
                pass

        self.data_version += 1
        self.brier.reset_baseline()

    def _signal_agreement(self, features: FeatureVector) -> float:
        signals = [
            np.sign(features.obi.mean()),
            np.sign(features.pressure.mean()),
            np.sign(features.intensity.mean()),
        ]
        if all(s == signals[0] for s in signals):
            return 1.0
        return 0.5
