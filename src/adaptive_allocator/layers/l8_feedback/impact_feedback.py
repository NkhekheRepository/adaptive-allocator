"""L8: Feedback loop — market impact and belief update with decay."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import numpy as np

from ...core.types import BeliefState, CalibratedEdge, FeatureVector, FillEvent, LatentState, RealizedExecution


@dataclass
class ImpactFeedback:
    impact_coef: float = 0.0001
    vol_feedback_coef: float = 0.1
    liq_depletion_coef: float = 0.05

    @classmethod
    def create(cls, impact_coef: float = 0.0001, vol_feedback_coef: float = 0.1, liq_depletion_coef: float = 0.05):
        return cls(impact_coef=impact_coef, vol_feedback_coef=vol_feedback_coef, liq_depletion_coef=liq_depletion_coef)

    def price_impact(self, qty: float, vol: float, avg_depth: float) -> float:
        return self.impact_coef * (qty / (avg_depth + 1e-10)) * (1 + vol * 10)

    def vol_shift(self, price_impact: float, current_vol: float) -> float:
        return current_vol + self.vol_feedback_coef * abs(price_impact) / (current_vol + 1e-10)

    def liq_depletion(self, qty: float, current_depth: float) -> float:
        return current_depth - self.liq_depletion_coef * qty

    def inject_into_kalman(self, latent: LatentState, fill: FillEvent, symbol_idx: int, avg_depth: float) -> LatentState:
        impact = self.price_impact(abs(fill.qty), latent.volatility_state[symbol_idx], avg_depth)
        sign = 1 if fill.side.value == "BUY" else -1
        latent.mu[symbol_idx] += sign * impact
        latent.v[symbol_idx] = sign * impact * 0.5
        latent.volatility_state[symbol_idx] = self.vol_shift(impact, latent.volatility_state[symbol_idx])
        return latent


@dataclass
class BeliefUpdater:
    belief_decay_alpha: float = 0.85
    regime_update_weight: float = 0.3
    signal_weights: np.ndarray = None
    belief_entropy_history: list[float] = field(default_factory=list)

    @classmethod
    def create(cls, belief_decay_alpha: float = 0.85, regime_update_weight: float = 0.3):
        return cls(belief_decay_alpha=belief_decay_alpha, regime_update_weight=regime_update_weight)

    def update(
        self,
        state: BeliefState,
        fill: RealizedExecution,
        expected_return: float,
        feature_vector: Optional[FeatureVector] = None,
    ) -> BeliefState:
        realized_return = (fill.avg_fill_price / (fill.avg_fill_price - fill.slippage) - 1) if fill.slippage != 0 else 0.0
        prediction_error = realized_return - expected_return

        if feature_vector is not None:
            self._update_signals(feature_vector, prediction_error)

        self.belief_entropy_history.append(state.entropy)
        if len(self.belief_entropy_history) > 500:
            self.belief_entropy_history.pop(0)

        state.mu_mean = state.mu_mean * self.belief_decay_alpha + (1 - self.belief_decay_alpha) * state.mu_mean
        new_entropy = -np.sum(state.regime_probs * np.log(state.regime_probs + 1e-10))
        state.entropy = new_entropy

        return state

    def _update_signals(self, features: FeatureVector, error: float):
        combined = np.concatenate([
            features.obi,
            features.pressure,
            features.intensity,
        ])
        if self.signal_weights is None:
            self.signal_weights = combined
        else:
            self.signal_weights = self.belief_decay_alpha * self.signal_weights + (1 - self.belief_decay_alpha) * combined * error

    def bayesian_regime_update(self, prior: np.ndarray, observation: np.ndarray, weight: float) -> np.ndarray:
        likelihood = np.abs(observation[: len(prior)])
        posterior_unnorm = prior * likelihood
        posterior = posterior_unnorm / (posterior_unnorm.sum() + 1e-10)
        return weight * posterior + (1 - weight) * prior


@dataclass
class FeedbackLoop:
    impact: ImpactFeedback
    updater: BeliefUpdater

    @classmethod
    def create(cls, **kwargs):
        return cls(impact=ImpactFeedback.create(**kwargs), updater=BeliefUpdater.create(**kwargs))

    def process_fill(
        self,
        fill: FillEvent,
        state: BeliefState,
        latent: LatentState,
        expected_return: float,
        feature_vector: Optional[FeatureVector],
        symbol_idx: int,
        avg_depth: float,
    ) -> tuple[BeliefState, LatentState]:
        exec_sim = RealizedExecution(
            requested_qty=fill.qty,
            realized_qty=fill.qty,
            avg_fill_price=fill.price,
            slippage=0.0,
            fill_time=fill.timestamp,
            execution_latency_ms=0.0,
            adverse_selection_flag=False,
            dampened=False,
        )
        new_state = self.updater.update(state, exec_sim, expected_return, feature_vector)
        new_latent = self.impact.inject_into_kalman(latent, fill, symbol_idx, avg_depth)
        return new_state, new_latent
