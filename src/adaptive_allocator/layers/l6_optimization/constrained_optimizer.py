"""L6: Constrained portfolio optimization via CVXPY with Ledoit-Wolf covariance."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import cvxpy as cp
import numpy as np

from ...core.types import AllocationVector, BeliefState, CalibratedEdge, LatentState

logger = logging.getLogger("allocator")


@dataclass
class CovarianceModel:
    n_assets: int
    regime_count: int = 4
    regime_covs: dict[int, np.ndarray] = field(default_factory=dict)
    historical_returns: list[np.ndarray] = field(default_factory=list)
    window: int = 500
    min_observations: int = 20
    shrinkage_critical_ratio: float = 2.0

    @classmethod
    def create(cls, n_assets: int, window: int = 500):
        return cls(n_assets=n_assets, window=window)

    def update(self, returns: np.ndarray, regime: int):
        self.historical_returns.append(returns.copy())
        if len(self.historical_returns) > self.window:
            self.historical_returns.pop(0)

    def regime_covariance(self, regime_probs: np.ndarray) -> np.ndarray:
        if len(self.historical_returns) < self.min_observations:
            return np.eye(self.n_assets) * 0.0004

        data = np.array(self.historical_returns[-self.window :])
        if data.shape[0] < self.n_assets * 2:
            base = np.eye(self.n_assets) * data[:, : self.n_assets].var() if data.size > 0 else 0.0004
            return base

        raw_cov = np.cov(data.T)
        if raw_cov.shape[0] != self.n_assets:
            return np.eye(self.n_assets) * 0.0004

        ratio = len(data) / self.n_assets
        if ratio < self.shrinkage_critical_ratio:
            cov = self._ledoit_wolf_shrinkage(data)
        else:
            cov = raw_cov

        cov = self._project_psd(cov)
        return cov

    def _ledoit_wolf_shrinkage(self, data: np.ndarray) -> np.ndarray:
        T, N = data.shape
        sample = np.cov(data.T)
        mu = np.trace(sample) / N
        target = mu * np.eye(N)
        delta = np.sum((data - data.mean(axis=0)) ** 2) / (T * N)
        shrinkage = min(1.0, delta / (np.sum((sample - target) ** 2) / N**2 + 1e-10))
        return (1 - shrinkage) * sample + shrinkage * target

    def _project_psd(self, M: np.ndarray) -> np.ndarray:
        try:
            eigvals, eigvecs = np.linalg.eigh(M)
            eigvals = np.maximum(eigvals, 1e-8)
            return eigvecs @ np.diag(eigvals) @ eigvecs.T
        except Exception:
            return np.eye(self.n_assets) * 0.0004


@dataclass
class RiskConstraints:
    max_leverage: float = 2.0
    max_per_asset: float = 0.20
    min_per_asset: float = -0.20
    max_drawdown: float = 0.20
    liquidity_capacity: float = 0.05
    VaR_confidence: float = 0.95

    def apply(self, w: cp.Variable, mu_hat: cp.Expression, Sigma: cp.Expression) -> list[cp.Constraint]:
        n = int(Sigma.shape[0])
        constraints = [
            cp.sum(cp.abs(w)) <= self.max_leverage,
            w <= self.max_per_asset,
            w >= self.min_per_asset,
            cp.quad_form(w, Sigma) <= self.max_drawdown**2 * (cp.norm(w, 1) ** 2 + 1e-6),
        ]
        return constraints


@dataclass
class ConstrainedOptimizer:
    n_assets: int
    symbols: list[str]
    risk_constraints: RiskConstraints
    cov_model: CovarianceModel
    risk_aversion: float = 1.5
    tcost_lambda: float = 0.001
    impact_regularization: float = 0.0005
    solver: str = "CLARABEL"
    fallback_solver: str = "SCS"
    planning_horizon: int = 3
    max_iterations: int = 1000
    current_weights: np.ndarray = None

    @classmethod
    def create(cls, symbols: list[str], risk_constraints: RiskConstraints, **kwargs):
        n = len(symbols)
        return cls(
            n_assets=n,
            symbols=symbols,
            risk_constraints=risk_constraints,
            cov_model=CovarianceModel.create(n),
            current_weights=np.zeros(n),
        )

    def optimize(
        self,
        regime_probs: np.ndarray,
        expected_returns: np.ndarray,
        inflight_positions: np.ndarray,
        max_exposure: float,
        regime: int,
        regime_stability: float,
    ) -> AllocationVector:
        Sigma = self.cov_model.regime_covariance(regime_probs)

        w = cp.Variable(self.n_assets)
        delta_w = w - self.current_weights

        expected_return = w @ expected_returns
        risk = cp.quad_form(w, Sigma)
        tcost = self.tcost_lambda * cp.sum(cp.abs(delta_w))
        impact = self.impact_regularization * cp.sum_squares(delta_w)

        if regime_stability < 0.5:
            risk_aversion = self.risk_aversion * 2.0
        elif regime in [2, 3]:
            risk_aversion = self.risk_aversion * 1.5
        else:
            risk_aversion = self.risk_aversion

        exposure_scale = max_exposure / max(self.risk_constraints.max_per_asset, max_exposure)
        scaled_max = self.risk_constraints.max_per_asset * exposure_scale

        constraints = [
            cp.sum(cp.abs(w)) <= self.risk_constraints.max_leverage,
            w <= scaled_max,
            w >= self.risk_constraints.min_per_asset,
        ]

        prob = cp.Problem(
            cp.Maximize(expected_return - risk_aversion * risk - tcost - impact),
            constraints,
        )

        try:
            prob.solve(solver=getattr(cp, self.solver), max_iters=self.max_iterations)
            if prob.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
                prob.solve(solver=getattr(cp, self.fallback_solver))
        except Exception:
            return AllocationVector(
                timestamp=datetime.utcnow(),
                symbols=self.symbols,
                weights=self.current_weights.copy(),
                confidence=0.0,
                regime=regime,
                expected_return=expected_returns,
                expected_risk=np.sqrt(np.dot(self.current_weights, Sigma @ self.current_weights)),
            )

        if prob.status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
            new_weights = np.array(w.value).flatten()
            new_weights = np.nan_to_num(new_weights, nan=0.0, posinf=0.0, neginf=0.0)
            self.current_weights = new_weights
        else:
            new_weights = self.current_weights.copy()

        expected_risk = np.sqrt(np.dot(new_weights, Sigma @ new_weights))

        return AllocationVector(
            timestamp=datetime.utcnow(),
            symbols=self.symbols,
            weights=new_weights,
            confidence=regime_stability,
            regime=regime,
            expected_return=expected_returns,
            expected_risk=expected_risk,
        )

    @classmethod
    def create_futures(cls, symbols: list[str], risk_constraints: RiskConstraints,
                       futures_config: any, **kwargs):
        n = len(symbols)
        return cls(
            n_assets=n,
            symbols=symbols,
            risk_constraints=risk_constraints,
            cov_model=CovarianceModel.create(n),
            current_weights=np.zeros(n),
        )

    def optimize_futures(
        self,
        regime_probs: np.ndarray,
        expected_returns: np.ndarray,
        current_positions: dict,
        margin_state: any,
        max_loss_remaining: float,
        regime: int,
        regime_stability: float,
        prices: dict[str, float],
        futures_config: any,
    ) -> list[tuple[str, float, str]]:
        """Returns list of (symbol, qty, side) to execute. Multiple trades = concurrent pairs."""
        results = []
        n_open = len([p for p in current_positions.values() if p.get("positionAmt", 0) != 0])

        if n_open >= futures_config.max_positions:
            return results

        if margin_state and margin_state.risk_level.value in ("DANGER", "LIQUIDATION"):
            logger.warning(f"Margin critical ({margin_state.risk_level.value}), skipping entry")
            return results

        total_notional = sum(
            abs(float(p.get("positionAmt", 0))) * prices.get(p.get("symbol", ""), 0)
            for p in current_positions.values()
        )
        if total_notional >= futures_config.max_portfolio_notional:
            return results

        if margin_state and abs(margin_state.total_realized_pnl) >= abs(futures_config.emergency_stop_pnl):
            logger.warning("Circuit breaker headroom exhausted")
            return results

        available_slots = futures_config.max_positions - n_open
        occupied_symbols = set(current_positions.keys())

        for idx in np.argsort(np.abs(expected_returns))[::-1][:available_slots]:
            sym_return = expected_returns[idx]
            if abs(sym_return) < 1e-8:
                continue

            sym = self.symbols[idx]
            if sym in occupied_symbols:
                continue

            price = prices.get(sym, 0)
            if price == 0:
                continue

            direction = "LONG" if sym_return > 0 else "SHORT"
            qty = futures_config.max_position_notional / price

            notional = qty * price
            if notional < futures_config.min_notional:
                continue

            remaining_budget = futures_config.max_portfolio_notional - total_notional
            if notional > remaining_budget:
                continue

            results.append((sym, qty, direction))
            occupied_symbols.add(sym)
            total_notional += notional

        return results
