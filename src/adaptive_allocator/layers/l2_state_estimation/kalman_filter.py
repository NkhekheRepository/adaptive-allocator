"""L2: State estimation via Kalman filter, particle filter, and RBPF."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import numpy as np
from scipy import stats

from ...core.types import LatentState, OrderBookSnapshot, MarketTick


@dataclass
class KalmanFilter:
    n_assets: int
    F: np.ndarray
    H: np.ndarray
    Q: np.ndarray
    R: np.ndarray
    mu: np.ndarray
    v: np.ndarray
    P: np.ndarray

    @classmethod
    def create(cls, n_assets: int, process_noise: float = 1e-4, obs_noise: float = 5e-4):
        F = np.zeros((2 * n_assets, 2 * n_assets))
        for i in range(n_assets):
            F[i, i] = 1.0
            F[i, n_assets + i] = 1.0
            F[n_assets + i, n_assets + i] = 1.0
        H = np.zeros((n_assets, 2 * n_assets))
        for i in range(n_assets):
            H[i, i] = 1.0
        Q = np.eye(2 * n_assets) * process_noise
        R = np.eye(n_assets) * obs_noise
        n = 2 * n_assets
        mu = np.zeros(n)
        v = np.zeros(n)
        P = np.eye(n) * 0.1
        return cls(n_assets=n_assets, F=F, H=H, Q=Q, R=R, mu=mu, v=v, P=P)

    def update(self, obs: np.ndarray, R_override: Optional[np.ndarray] = None):
        R = R_override if R_override is not None else self.R
        S = self.H @ self.P @ self.H.T + R
        try:
            Sinv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            Sinv = np.linalg.pinv(S)
        K = self.P @ self.H.T @ Sinv
        y = obs - self.H @ self.mu
        self.mu = self.mu + K @ y
        I = np.eye(self.P.shape[0])
        self.P = (I - K @ self.H) @ self.P

    def predict(self) -> tuple[np.ndarray, np.ndarray]:
        mu_pred = self.F @ self.mu
        P_pred = self.F @ self.P @ self.F.T + self.Q
        return mu_pred, P_pred

    def step(self, obs: np.ndarray, R_override: Optional[np.ndarray] = None):
        mu_pred, P_pred = self.predict()
        self.mu = mu_pred
        self.P = P_pred
        self.update(obs, R_override)
        return self.mu[: self.n_assets], self.mu[self.n_assets :], self.P[: self.n_assets, : self.n_assets]

    def adaptive_R(self, innovation: np.ndarray, alpha: float = 0.1):
        innov_cov = np.outer(innovation, innovation)
        self.R = alpha * innov_cov + (1 - alpha) * self.R
        self.R = np.maximum(self.R, np.eye(self.n_assets) * 1e-8)

    def get_state(self) -> LatentState:
        return LatentState(
            timestamp=datetime.utcnow(),
            mu=self.mu[: self.n_assets],
            v=self.mu[self.n_assets :],
            sigma=np.sqrt(np.diag(self.P[: self.n_assets, : self.n_assets])),
            regime_probs=np.ones(4) / 4,
            filter_cov=self.P,
            obs_noise_R=self.R,
            volatility_state=np.ones(self.n_assets) * 0.02,
        )


@dataclass
class ParticleFilter:
    n_particles: int
    n_states: int
    weights: np.ndarray
    particles: np.ndarray
    mean: np.ndarray
    cov: np.ndarray

    @classmethod
    def create(cls, n_particles: int = 512, n_states: int = 4):
        particles = np.random.dirichlet(np.ones(n_states), size=n_particles)
        weights = np.ones(n_particles) / n_particles
        return cls(
            n_particles=n_particles,
            n_states=n_states,
            weights=weights,
            particles=particles,
            mean=np.ones(n_states) / n_states,
            cov=np.eye(n_states) * 0.01,
        )

    def predict(self, transition_matrix: np.ndarray, process_noise: float = 0.01):
        self.particles = self.particles @ transition_matrix.T
        self.particles += np.random.randn(self.n_particles, self.n_states) * process_noise
        self.particles = np.clip(self.particles, 0.001, 0.999)
        row_sums = self.particles.sum(axis=1, keepdims=True)
        self.particles /= row_sums

    def update(self, obs_likelihoods: np.ndarray):
        likelihoods = np.dot(self.particles, obs_likelihoods)
        self.weights = self.weights * likelihoods
        self.weights = self.weights / self.weights.sum()

    def resample(self, threshold: float = 0.5):
        ess = 1.0 / (self.weights @ self.weights)
        if ess < self.n_particles * threshold:
            indices = np.random.choice(self.n_particles, size=self.n_particles, p=self.weights)
            self.particles = self.particles[indices]
            self.weights = np.ones(self.n_particles) / self.n_particles

    def estimate(self):
        self.mean = self.particles.T @ self.weights
        cov = self.particles.T @ np.diag(self.weights) @ self.particles - np.outer(self.mean, self.mean)
        self.cov = cov + np.eye(self.n_states) * 1e-6
        return self.mean, self.cov


@dataclass
class RBPFilter:
    kalman: KalmanFilter
    particle: ParticleFilter
    transition_matrix: np.ndarray

    @classmethod
    def create(cls, n_assets: int, n_particles: int = 512, process_noise: float = 1e-4, obs_noise: float = 5e-4):
        kalman = KalmanFilter.create(n_assets, process_noise, obs_noise)
        particle = ParticleFilter.create(n_particles, n_states=4)
        K = 4
        trans = np.full((K, K), 1.0 / K)
        return cls(kalman=kalman, particle=particle, transition_matrix=trans)

    def step(self, obs: np.ndarray, regime_likelihoods: np.ndarray, R_override: Optional[np.ndarray] = None):
        self.kalman.step(obs, R_override)
        self.particle.predict(self.transition_matrix)
        self.particle.update(regime_likelihoods)
        self.particle.resample()
        return self.particle.estimate()

    def update_transition(self, new_matrix: np.ndarray):
        self.transition_matrix = new_matrix

    def get_state(self) -> LatentState:
        state = self.kalman.get_state()
        regime_mean, regime_cov = self.particle.estimate()
        state.regime_probs = regime_mean
        return state


@dataclass
class VolatilityEstimator:
    spans: tuple[int, int, int]
    alphas: tuple[float, float, float]
    vol_short: np.ndarray
    vol_medium: np.ndarray
    vol_long: np.ndarray
    ewma_vol: np.ndarray
    garch_alpha: float

    @classmethod
    def create(cls, n_assets: int, spans: tuple[int, int, int] = (20, 60, 240), garch_alpha: float = 0.1):
        alphas = tuple(2.0 / (s + 1) for s in spans)
        return cls(
            spans=spans,
            alphas=alphas,
            vol_short=np.ones(n_assets) * 0.02,
            vol_medium=np.ones(n_assets) * 0.02,
            vol_long=np.ones(n_assets) * 0.02,
            ewma_vol=np.ones(n_assets) * 0.02,
            garch_alpha=garch_alpha,
        )

    def update(self, returns: np.ndarray):
        for a, s in zip(self.alphas, self.spans):
            pass
        self.vol_short = self._ewma_update(self.vol_short, returns, self.alphas[0])
        self.vol_medium = self._ewma_update(self.vol_medium, returns, self.alphas[1])
        self.vol_long = self._ewma_update(self.vol_long, returns, self.alphas[2])
        self.ewma_vol = self._ewma_update(self.ewma_vol, returns, self.alphas[1])
        ret_sq = returns**2
        self.ewma_vol = (1 - self.garch_alpha) * self.ewma_vol + self.garch_alpha * ret_sq
        self.ewma_vol = np.sqrt(np.clip(self.ewma_vol, 1e-10, None))

    def _ewma_update(self, prev: np.ndarray, ret: np.ndarray, alpha: float) -> np.ndarray:
        return alpha * np.abs(ret) + (1 - alpha) * prev

    def volatility_state(self, thresholds: np.ndarray) -> np.ndarray:
        ratio = self.ewma_vol / (self.vol_long + 1e-10)
        states = np.zeros_like(self.ewma_vol, dtype=int)
        for i, t in enumerate(thresholds):
            if ratio[i] > t * 3:
                states[i] = 3
            elif ratio[i] > t * 2:
                states[i] = 2
            elif ratio[i] > t:
                states[i] = 1
        return states.astype(float)

    def get_state(self, n_assets: int) -> np.ndarray:
        return self.ewma_vol


@dataclass
class HybridFilter:
    rbp: RBPFilter
    volatility: VolatilityEstimator
    regime_stability: float
    stability_high: float
    stability_low: float

    @classmethod
    def create(cls, n_assets: int, stability_high: float = 0.80, stability_low: float = 0.50, num_particles: int = 512, **kwargs):
        rbp = RBPFilter.create(n_assets, n_particles=num_particles, **kwargs)
        volatility = VolatilityEstimator.create(n_assets, **kwargs)
        return cls(rbp=rbp, volatility=volatility, regime_stability=0.5, stability_high=stability_high, stability_low=stability_low, **kwargs)

    def step(
        self,
        obs: np.ndarray,
        regime_likelihoods: np.ndarray,
        returns: Optional[np.ndarray] = None,
        R_override: Optional[np.ndarray] = None,
    ):
        self.rbp.step(obs, regime_likelihoods, R_override)
        if returns is not None:
            self.volatility.update(returns)
        regime_mean, regime_cov = self.rbp.particle.estimate()
        regime_entropy = -np.sum(regime_mean * np.log(regime_mean + 1e-10))
        self.regime_stability = 1.0 - regime_entropy / np.log(4)
        return self.rbp.get_state()

    def get_state(self) -> LatentState:
        state = self.rbp.get_state()
        state.volatility_state = self.volatility.get_state(state.mu.shape[0])
        return state
