"""L4: Regime inference via HMM, changepoint detection, and regime manifold."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import numpy as np
from sklearn.decomposition import PCA
from hmmlearn import hmm


@dataclass
class RegimeLabel:
    TRENDING = 0
    MEAN_REVERSION = 1
    VOLATILITY_SHOCK = 2
    LIQUIDITY_STRESS = 3


@dataclass
class HMMRegimeModel:
    n_states: int = 4
    model: Optional[hmm.GaussianHMM] = None
    window_size: int = 500
    features_buffer: list[np.ndarray] = field(default_factory=list)
    fitted: bool = False
    trans_matrix: np.ndarray = field(
        default_factory=lambda: np.ones((4, 4)) / 4.0
    )

    @classmethod
    def create(cls, n_states: int = 4, window_size: int = 500):
        return cls(n_states=n_states, window_size=window_size)

    def update(self, features: np.ndarray) -> np.ndarray:
        self.features_buffer.append(features.copy())
        if len(self.features_buffer) > self.window_size:
            self.features_buffer.pop(0)
        if len(self.features_buffer) >= max(100, self.window_size // 5) and not self.fitted:
            self._fit()
        if self.fitted:
            return self._online_update()
        return np.ones(self.n_states) / self.n_states

    def _fit(self):
        try:
            data = np.array(self.features_buffer)
            if data.shape[0] < 20:
                return
            self.model = hmm.GaussianHMM(
                n_components=self.n_states,
                covariance_type="full",
                n_iter=50,
                random_state=42,
            )
            self.model.fit(data)
            self.fitted = True
            self.trans_matrix = self.model.transmat_
        except Exception:
            pass

    def _online_update(self) -> np.ndarray:
        if self.model is None:
            return np.ones(self.n_states) / self.n_states
        try:
            last_features = self.features_buffer[-1].reshape(1, -1)
            posteriors = self.model.predict_proba(last_features)
            return posteriors[0]
        except Exception:
            return np.ones(self.n_states) / self.n_states

    def regime_likelihoods(self, features: np.ndarray) -> np.ndarray:
        if not self.fitted or self.model is None:
            return np.ones(self.n_states) / self.n_states
        try:
            return self.model.predict_proba(features.reshape(1, -1))[0]
        except Exception:
            return np.ones(self.n_states) / self.n_states


@dataclass
class ChangepointDetector:
    cusum_pos: np.ndarray
    cusum_neg: np.ndarray
    hinkley_stat: np.ndarray
    cusum_threshold: float
    hinkley_threshold: float
    drift_threshold: float
    initialized: bool

    @classmethod
    def create(cls, n_assets: int = 10, cusum_threshold: float = 5.0, hinkley_threshold: float = 1.0, drift_threshold: float = 0.001):
        return cls(
            cusum_pos=np.zeros(n_assets),
            cusum_neg=np.zeros(n_assets),
            hinkley_stat=np.zeros(n_assets),
            cusum_threshold=cusum_threshold,
            hinkley_threshold=hinkley_threshold,
            drift_threshold=drift_threshold,
            initialized=False,
        )

    def update(self, errors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.initialized = True
        self.cusum_pos = np.maximum(0, self.cusum_pos + errors - self.drift_threshold)
        self.cusum_neg = np.maximum(0, self.cusum_neg - errors - self.drift_threshold)
        self.hinkley_stat = np.abs(np.cumsum(errors)[-1] if len(errors) > 0 else 0.0)
        return self.cusum_pos.copy(), self.cusum_neg.copy()

    def should_refit(self) -> bool:
        return bool(np.any(self.cusum_pos > self.cusum_threshold) or np.any(self.cusum_neg > self.cusum_threshold))


@dataclass
class RegimeManifold:
    pca: PCA
    n_components: int = 8
    feature_buffer: list[np.ndarray] = field(default_factory=list)
    centroids: np.ndarray = field(
        default_factory=lambda: np.array(
            [[0.5, 0.3], [0.2, 0.7], [0.8, 0.5], [0.4, 0.4]]
        )
    )
    min_samples_for_fit: int = 100
    stability_score: float = 0.5

    @classmethod
    def create(cls, n_components: int = 8):
        return cls(pca=PCA(n_components=n_components), n_components=n_components)

    def embed(self, features: np.ndarray) -> np.ndarray:
        self.feature_buffer.append(features.copy())
        if len(self.feature_buffer) > 500:
            self.feature_buffer.pop(0)
        if len(self.feature_buffer) >= self.min_samples_for_fit:
            return self._transform(features)
        return np.zeros(self.n_components)

    def _transform(self, features: np.ndarray) -> np.ndarray:
        if not self.feature_buffer:
            return np.zeros(self.n_components)
        try:
            self.pca.fit(self.feature_buffer)
            return self.pca.transform(features.reshape(1, -1))[0]
        except Exception:
            return np.zeros(self.n_components)

    def stability(self, embedding: np.ndarray, regime_probs: np.ndarray) -> float:
        if not self.feature_buffer:
            return 0.5
        dominant = np.argmax(regime_probs)
        dists = np.linalg.norm(self.centroids - embedding[: len(self.centroids[0])], axis=1)
        min_dist = dists[dominant] if dominant < len(dists) else dists.min()
        self.stability_score = 1.0 - np.tanh(min_dist * 5)
        return self.stability_score


@dataclass
class RegimeInference:
    hmm: HMMRegimeModel
    changepoint: ChangepointDetector
    manifold: RegimeManifold
    regime_names: list[str] = field(
        default_factory=lambda: ["TRENDING", "MEAN_REVERSION", "VOLATILITY_SHOCK", "LIQUIDITY_STRESS"]
    )

    @classmethod
    def create(cls, n_assets: int = 10, n_states: int = 4, window_size: int = 500, manifold_dim: int = 8):
        return cls(
            hmm=HMMRegimeModel.create(n_states=n_states, window_size=window_size),
            changepoint=ChangepointDetector.create(n_assets=n_assets),
            manifold=RegimeManifold.create(n_components=manifold_dim),
        )

    def infer(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        regime_probs = self.hmm.update(features)
        regime_likelihoods = self.hmm.regime_likelihoods(features)
        embedding = self.manifold.embed(features)
        stability = self.manifold.stability(embedding, regime_probs)
        baseline = regime_probs.mean() if len(regime_probs) > 1 else regime_probs[0]
        errors = np.abs(features - baseline)
        self.changepoint.update(errors)
        return regime_probs, regime_likelihoods, stability
