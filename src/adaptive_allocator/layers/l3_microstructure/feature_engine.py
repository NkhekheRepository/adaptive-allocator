"""L3: Market microstructure feature extraction from latent state and order book."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
from scipy.optimize import curve_fit

from ...core.types import FeatureVector, LatentState, OrderBookSnapshot, MarketTick


def _exp_decay(x: np.ndarray, a: float, lam: float) -> np.ndarray:
    return a * np.exp(-lam * x)


@dataclass
class MicrostructureFeatureEngine:
    n_assets: int
    symbols: list[str]
    obi_history: list[np.ndarray] = field(default_factory=list)
    spread_history: list[np.ndarray] = field(default_factory=list)
    intensity_history: list[np.ndarray] = field(default_factory=list)
    trade_count_history: list[int] = field(default_factory=list)
    update_ts_history: list[float] = field(default_factory=list)
    obi_window: int = 50
    spread_window: int = 20
    intensity_window: int = 50
    depth_levels: int = 10
    update_id_history: dict[str, list[int]] = field(default_factory=dict)

    @classmethod
    def create(cls, symbols: list[str], **kwargs):
        n = len(symbols)
        return cls(
            n_assets=n,
            symbols=symbols,
            obi_history=[],
            spread_history=[],
            intensity_history=[],
            trade_count_history=[],
            update_ts_history=[],
            update_id_history={s: [] for s in symbols},
        )

    def extract(
        self,
        order_books: dict[str, OrderBookSnapshot],
        ticks: dict[str, MarketTick],
        latent: LatentState,
    ) -> FeatureVector:
        n = self.n_assets
        obi = np.zeros(n)
        spread_vol = np.zeros(n)
        intensity = np.zeros(n)
        depth_decay = np.zeros(n)
        pressure = np.zeros(n)
        vol_adj_spread = np.zeros(n)
        queue_urgency = np.zeros(n)

        for i, sym in enumerate(self.symbols):
            ob = order_books.get(sym)
            tick = ticks.get(sym)

            if ob:
                obi[i] = ob.order_imbalance(self.depth_levels)
                spread = ob.spread
                if spread > 0:
                    vol_adj_spread[i] = spread / (ob.mid_price * latent.volatility_state[i] + 1e-10)
                depth_decay[i] = self._compute_depth_decay(ob, i)

                if tick:
                    intensity[i] = self._compute_intensity(sym, tick, i)
                    pressure[i] = self._compute_pressure(tick, obi[i])
                    queue_urgency[i] = self._compute_queue_urgency(sym, i)

            spread_vol[i] = self._compute_spread_vol(i)

            if ob:
                self.obi_history.append(np.append(self.obi_history[-1] if self.obi_history else np.zeros(n), obi[i])[-n:])
            else:
                self.obi_history.append(np.zeros(n))

        self.spread_history.append(spread_vol.copy())
        self.trade_count_history.append(sum(t.trade_count for t in ticks.values()))

        return FeatureVector(
            timestamp=datetime.utcnow(),
            obi=obi,
            spread_vol=spread_vol,
            intensity=intensity,
            depth_decay=depth_decay,
            pressure=pressure,
            vol_adjusted_spread=vol_adj_spread,
            queue_urgency=queue_urgency,
        )

    def _compute_depth_decay(self, ob: OrderBookSnapshot, asset_idx: int) -> float:
        if len(ob.bids) < 2:
            return 0.0
        depths = np.array([l.quantity for l in ob.bids[: self.depth_levels]])
        x = np.arange(len(depths))
        try:
            popt, _ = curve_fit(_exp_decay, x, depths, p0=[depths[0], 0.1], maxfev=1000)
            return popt[1]
        except Exception:
            return 0.0

    def _compute_spread_vol(self, asset_idx: int) -> float:
        if len(self.spread_history) < self.spread_window:
            return 0.0
        window = np.array(self.spread_history[-self.spread_window :])
        return window[:, asset_idx].std() if window.size > 0 else 0.0

    def _compute_intensity(self, symbol: str, tick: MarketTick, asset_idx: int) -> float:
        return float(tick.trade_count)

    def _compute_pressure(self, tick: MarketTick, obi: float) -> float:
        signed_vol = tick.volume if tick.bid < tick.ask else -tick.volume
        return signed_vol * obi

    def _compute_queue_urgency(self, symbol: str, asset_idx: int) -> float:
        ids = self.update_id_history.get(symbol, [])
        if len(ids) < 2:
            return 0.0
        return float(ids[-1] - ids[0]) if len(ids) >= 2 else 0.0

    def update_book(self, ob: OrderBookSnapshot):
        if ob.symbol not in self.update_id_history:
            self.update_id_history[ob.symbol] = []
        self.update_id_history[ob.symbol].append(ob.update_id)
        max_len = 1000
        if len(self.update_id_history[ob.symbol]) > max_len:
            self.update_id_history[ob.symbol] = self.update_id_history[ob.symbol][-max_len:]
