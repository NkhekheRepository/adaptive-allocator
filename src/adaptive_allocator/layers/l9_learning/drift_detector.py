"""L9: Online learning — drift detection, incremental updating, retrain triggers."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import numpy as np
from sklearn.decomposition import PCA


@dataclass
class ADWIN:
    width: int = 100
    delta: float = 0.002
    window: list[float] = field(default_factory=list)
    total: float = 0.0
    sq_total: float = 0.0
    detected_change: bool = False

    @classmethod
    def create(cls, width: int = 100, delta: float = 0.002):
        return cls(width=width, delta=delta)

    def update(self, value: float) -> bool:
        self.window.append(value)
        if len(self.window) > self.width:
            removed = self.window.pop(0)
            self.total -= removed
            self.sq_total -= removed**2

        self.total += value
        self.sq_total += value**2
        n = len(self.window)

        if n < 10:
            return False

        mean = self.total / n
        var = (self.sq_total / n) - mean**2
        eps = np.sqrt((1 / (2 * n)) * np.log(4 / self.delta))
        if abs(mean) > eps:
            self.detected_change = True
            return True
        return False

    def should_alert(self) -> bool:
        return self.detected_change

    def reset(self):
        self.detected_change = False
        self.window = []
        self.total = 0.0
        self.sq_total = 0.0


@dataclass
class EmbeddingDriftDetector:
    pca: PCA
    baseline_embedding: Optional[np.ndarray] = None
    feature_buffer: list = field(default_factory=list)
    buffer_size: int = 200
    shift_sigma_threshold: float = 2.0
    min_samples: int = 100
    detected_shift: bool = False

    @classmethod
    def create(cls, n_components: int = 4, buffer_size: int = 200, shift_sigma_threshold: float = 2.0):
        return cls(
            pca=PCA(n_components=n_components),
            buffer_size=buffer_size,
            shift_sigma_threshold=shift_sigma_threshold,
            min_samples=min(100, max(10, buffer_size)),
        )

    def update(self, features: np.ndarray) -> bool:
        self.feature_buffer.append(features.copy())
        if len(self.feature_buffer) > self.buffer_size:
            self.feature_buffer.pop(0)

        if len(self.feature_buffer) < self.min_samples:
            return False

        try:
            self.pca.fit(self.feature_buffer)
            current_embedding = self.pca.transform(features.reshape(1, -1))[0]

            if self.baseline_embedding is None:
                self.baseline_embedding = current_embedding.copy()
                return False

            distance = np.linalg.norm(current_embedding - self.baseline_embedding)
            baseline_var = np.var(self.feature_buffer, axis=0).mean()
            threshold = self.shift_sigma_threshold * np.sqrt(baseline_var)

            if distance > threshold:
                self.detected_shift = True
                self.baseline_embedding = current_embedding.copy()
                return True
        except Exception:
            pass
        return False

    def should_alert(self) -> bool:
        return self.detected_shift

    def reset(self):
        self.detected_shift = False
        self.baseline_embedding = None
        self.feature_buffer = []


@dataclass
class DriftDetector:
    adwin: ADWIN = field(default_factory=lambda: ADWIN.create())
    cusum_errors: list = field(default_factory=list)
    cusum_max_ref: float = 10.0
    embedding_drift: EmbeddingDriftDetector = field(default_factory=lambda: EmbeddingDriftDetector.create())

    @classmethod
    def create(cls, adwin_width: int = 100, adwin_delta: float = 0.002, cusum_max_ref: float = 10.0):
        return cls(
            adwin=ADWIN.create(width=adwin_width, delta=adwin_delta),
            cusum_max_ref=cusum_max_ref,
            embedding_drift=EmbeddingDriftDetector.create(),
        )

    def update(self, actual_return: float, predicted_return: float, features: np.ndarray) -> bool:
        error = actual_return - predicted_return
        self.cusum_errors.append(error)
        if len(self.cusum_errors) > 500:
            self.cusum_errors.pop(0)

        adwin_change = self.adwin.update(error)
        embedding_shift = self.embedding_drift.update(features)

        return adwin_change or embedding_shift

    def should_alert(self) -> tuple[bool, str]:
        if self.adwin.should_alert():
            return True, "adwin"
        if self.embedding_drift.should_alert():
            return True, "embedding_shift"
        return False, ""

    def reset(self):
        self.adwin.reset()
        self.embedding_drift.reset()
        self.cusum_errors = []


@dataclass
class IncrementalUpdater:
    obs_noise_R: np.ndarray
    obs_noise_R_alpha: float = 0.1
    transition_matrix: np.ndarray = None

    @classmethod
    def create(cls, n_assets: int):
        return cls(obs_noise_R=np.eye(n_assets) * 0.0005)

    def update_kalman_R(self, innovation: np.ndarray):
        innov_cov = np.outer(innovation, innovation)
        self.obs_noise_R = self.obs_noise_R_alpha * innov_cov + (1 - self.obs_noise_R_alpha) * self.obs_noise_R
        self.obs_noise_R = np.maximum(self.obs_noise_R, np.eye(len(self.obs_noise_R)) * 1e-8)

    def update_hmm_transition(self, prior: np.ndarray, posterior: np.ndarray, alpha: float = 0.1) -> np.ndarray:
        if self.transition_matrix is None:
            self.transition_matrix = np.ones((4, 4)) / 4.0

        for i in range(4):
            for j in range(4):
                self.transition_matrix[i, j] = (1 - alpha) * self.transition_matrix[i, j] + alpha * prior[i] * posterior[j]

        row_sums = self.transition_matrix.sum(axis=1, keepdims=True)
        self.transition_matrix /= row_sums + 1e-10
        return self.transition_matrix


@dataclass
class RetrainTrigger:
    drift_detector: DriftDetector
    brier_score_current: float = 0.25
    brier_score_baseline: float = 0.25
    brier_degradation_threshold: float = 0.30
    feature_importance_history: list[np.ndarray] = field(default_factory=list)
    manual_trigger: bool = False
    retrain_count: int = 0

    @classmethod
    def create(cls, brier_baseline: float = 0.25, brier_degradation: float = 0.30):
        return cls(drift_detector=DriftDetector.create(), brier_score_baseline=brier_baseline, brier_degradation_threshold=brier_degradation)

    def check(
        self,
        actual_return: float,
        predicted_return: float,
        features: np.ndarray,
        brier_score: float,
    ) -> bool:
        drift_alert, _ = self.drift_detector.should_alert()

        if drift_alert:
            self.retrain_count += 1
            return True

        self.brier_score_current = brier_score
        brier_degraded = self.brier_score_current > self.brier_score_baseline * (1 + self.brier_degradation_threshold)
        if brier_degraded:
            self.retrain_count += 1
            return True

        if self.manual_trigger:
            self.manual_trigger = False
            self.retrain_count += 1
            return True

        return False

    def should_retrain(self) -> bool:
        return self.retrain_count > 0

    def trigger_manual(self):
        self.manual_trigger = True

    def reset(self):
        self.retrain_count = 0
        self.drift_detector.reset()
