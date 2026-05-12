"""Core data types for the adaptive allocator POMDP system."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Literal, Optional

import numpy as np
from pydantic import BaseModel, Field


class OrderStatus(StrEnum):
    PENDING = "PENDING"
    OPEN = "OPEN"
    PARTIAL = "PARTIAL"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    EXPIRED = "EXPIRED"
    REJECTED = "REJECTED"


class OrderSide(StrEnum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(StrEnum):
    IOC = "IOC"
    LIMIT = "LIMIT"
    TWAP = "TWAP"


class RegimeType(StrEnum):
    TRENDING = "TRENDING"
    MEAN_REVERSION = "MEAN_REVERSION"
    VOLATILITY_SHOCK = "VOLATILITY_SHOCK"
    LIQUIDITY_STRESS = "LIQUIDITY_STRESS"


class BootstrapPhase(StrEnum):
    SYNTHETIC = "synthetic"
    TRANSITIONING = "transitioning"
    REAL = "real"


class MarketTick(BaseModel):
    symbol: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    mid_price: float
    bid: float
    ask: float
    volume: float = 0.0
    trade_count: int = 0
    update_id: int = 0


class OrderBookLevel(BaseModel):
    price: float
    quantity: float


class OrderBookSnapshot(BaseModel):
    symbol: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    bids: list[OrderBookLevel] = Field(default_factory=list)
    asks: list[OrderBookLevel] = Field(default_factory=list)
    update_id: int = 0

    @property
    def spread(self) -> float:
        if not self.asks or not self.bids:
            return 0.0
        return self.asks[0].price - self.bids[0].price

    @property
    def mid_price(self) -> float:
        if not self.asks or not self.bids:
            return 0.0
        return (self.asks[0].price + self.bids[0].price) / 2

    def order_imbalance(self, depth: int = 5) -> float:
        bid_vol = sum(l.quantity for l in self.bids[:depth])
        ask_vol = sum(l.quantity for l in self.asks[:depth])
        total = bid_vol + ask_vol
        if total == 0:
            return 0.0
        return (bid_vol - ask_vol) / total


class FillEvent(BaseModel):
    client_order_id: str
    exchange_order_id: Optional[str] = None
    symbol: str
    side: OrderSide
    qty: float
    price: float
    commission: float = 0.0
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# DEPRECATED — use TradeRecord dataclass at line ~585 which has the full field set.
# This BaseModel version lacks: entry_price, exit_price, entry_time, exit_time,
# exit_reason, confidence, regime_at_entry, regime_at_exit, holding_period_seconds.
class TradeRecord(BaseModel):
    symbol: str
    side: OrderSide
    qty: float
    price: float
    commission: float = 0.0
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    pnl: float = 0.0
    expected_pnl: float = 0.0
    is_synthetic: bool = False


@dataclass
class LatentState:
    timestamp: datetime
    mu: np.ndarray
    v: np.ndarray
    sigma: np.ndarray
    regime_probs: np.ndarray
    filter_cov: np.ndarray
    obs_noise_R: np.ndarray
    volatility_state: np.ndarray


@dataclass
class BeliefState:
    mu_mean: np.ndarray
    mu_cov: np.ndarray
    v_mean: np.ndarray
    v_cov: np.ndarray
    sigma: np.ndarray
    regime_probs: np.ndarray
    regime_embedding: np.ndarray
    regime_stability: float
    entropy: float


@dataclass
class FeatureVector:
    timestamp: datetime
    obi: np.ndarray
    spread_vol: np.ndarray
    intensity: np.ndarray
    depth_decay: np.ndarray
    pressure: np.ndarray
    vol_adjusted_spread: np.ndarray
    queue_urgency: np.ndarray


@dataclass
class CalibratedEdge:
    symbol: str
    p_edge: float
    ci_lower: float
    ci_upper: float
    source: Literal["synthetic", "real"]
    data_version: int
    brier_score: float


@dataclass
class AllocationVector:
    timestamp: datetime
    symbols: list[str]
    weights: np.ndarray
    confidence: float
    regime: int
    expected_return: np.ndarray
    expected_risk: np.ndarray


@dataclass
class RealizedExecution:
    requested_qty: float
    realized_qty: float
    avg_fill_price: float
    slippage: float
    fill_time: datetime
    execution_latency_ms: float
    adverse_selection_flag: bool
    dampened: bool


@dataclass
class LivePrice:
    bid: float
    ask: float
    mid: float
    timestamp: datetime

    @property
    def spread_bps(self) -> float:
        if self.mid == 0:
            return 0.0
        return (self.ask - self.bid) / self.mid * 10000


class OrderEvent(StrEnum):
    SUBMITTED = "submitted"
    ACKED = "acked"
    PARTIAL_FILL = "partial_fill"
    FILLED = "filled"
    CANCELLED = "cancelled"
    EXPIRED = "expired"
    REJECTED = "rejected"


@dataclass
class Order:
    client_order_id: str
    exchange_order_id: Optional[str]
    symbol: str
    side: OrderSide
    order_type: OrderType
    status: OrderStatus
    requested_qty: float
    filled_qty: float
    remaining_qty: float
    avg_fill_price: float
    prices: list[float]
    submitted_at: datetime
    last_update: datetime
    fill_events: list[FillEvent]
    cancel_after: Optional[datetime] = None
    retry_count: int = 0

    @property
    def net_position_delta(self) -> float:
        sign = 1 if self.side == OrderSide.BUY else -1
        return sign * (self.requested_qty - self.filled_qty)


@dataclass
class PositionLedger:
    positions: dict[str, float]
    realized_pnl: float
    unrealized_pnl: float
    trade_log: list[TradeRecord]
    max_drawdown: float
    current_drawdown: float
    peak_value: float
    current_value: float

    def __init__(self):
        self.positions = {}
        self.realized_pnl = 0.0
        self.unrealized_pnl = 0.0
        self.trade_log = []
        self.max_drawdown = 0.0
        self.current_drawdown = 0.0
        self.peak_value = 1.0
        self.current_value = 1.0

    def apply_fill(self, fill: FillEvent):
        prev = self.positions.get(fill.symbol, 0.0)
        sign = 1 if fill.side == OrderSide.BUY else -1
        self.positions[fill.symbol] = prev + sign * fill.qty

        if (prev > 0 and sign < 0) or (prev < 0 and sign > 0):
            self.realized_pnl += sign * fill.qty * fill.price

        self.trade_log.append(
            TradeRecord(
                symbol=fill.symbol,
                side=fill.side,
                qty=fill.qty,
                price=fill.price,
                commission=fill.commission,
                timestamp=fill.timestamp,
            )
        )
        self._update_drawdown()

    def _update_drawdown(self):
        self.current_value = max(self.current_value, self.current_value + self.realized_pnl)
        self.current_drawdown = (self.peak_value - self.current_value) / self.peak_value
        self.max_drawdown = max(self.max_drawdown, self.current_drawdown)


@dataclass
class SharedExecutionState:
    current_positions: dict[str, float]
    live_prices: dict[str, LivePrice]
    regime_confidence: float
    target_alloc: Optional[AllocationVector]
    last_decision_ts: float
    last_fill_ts: float
    loop_start_ts: float
    synthetic_trade_count: int
    real_trade_count: int
    current_features: Optional[FeatureVector]
    current_state: Optional[BeliefState]
    current_regime: int

    def __init__(self, symbols: list[str]):
        self.current_positions = {s: 0.0 for s in symbols}
        self.live_prices = {}
        self.regime_confidence = 0.5
        self.target_alloc = None
        self.last_decision_ts = 0.0
        self.last_fill_ts = 0.0
        self.loop_start_ts = 0.0
        self.synthetic_trade_count = 0
        self.real_trade_count = 0
        self.current_features = None
        self.current_state = None
        self.current_regime = 0


@dataclass
class BootstrapManager:
    phase: BootstrapPhase
    synthetic_trade_count: int
    real_trade_count: int
    min_real_trades: int
    synthetic_confidence_start: float
    synthetic_confidence_end: float
    max_exposure_synthetic: float
    max_exposure_real: float

    def __init__(
        self,
        min_real_trades: int = 100,
        synthetic_confidence_start: float = 0.9,
        synthetic_confidence_end: float = 0.5,
        max_exposure_synthetic: float = 0.05,
        max_exposure_real: float = 0.20,
    ):
        self.phase = BootstrapPhase.SYNTHETIC
        self.synthetic_trade_count = 0
        self.real_trade_count = 0
        self.min_real_trades = min_real_trades
        self.synthetic_confidence_start = synthetic_confidence_start
        self.synthetic_confidence_end = synthetic_confidence_end
        self.max_exposure_synthetic = max_exposure_synthetic
        self.max_exposure_real = max_exposure_real
        self._update_phase()

    def _update_phase(self):
        if self.real_trade_count >= self.min_real_trades:
            self.phase = BootstrapPhase.REAL
        elif self.real_trade_count >= 50:
            self.phase = BootstrapPhase.TRANSITIONING
        else:
            self.phase = BootstrapPhase.SYNTHETIC

    def synthetic_confidence(self) -> float:
        ratio = min(1.0, self.synthetic_trade_count / 100)
        return self.synthetic_confidence_start - ratio * (
            self.synthetic_confidence_start - self.synthetic_confidence_end
        )

    def max_exposure(self) -> float:
        if self.phase == BootstrapPhase.REAL:
            return self.max_exposure_real
        elif self.phase == BootstrapPhase.TRANSITIONING:
            t = self.real_trade_count / self.min_real_trades
            return self.max_exposure_synthetic + t * (self.max_exposure_real - self.max_exposure_synthetic)
        else:
            return self.max_exposure_synthetic

    def add_synthetic_trade(self):
        self.synthetic_trade_count += 1

    def add_real_trade(self):
        self.real_trade_count += 1
        self._update_phase()


class PositionSide(StrEnum):
    LONG = "LONG"
    SHORT = "SHORT"
    BOTH = "BOTH"


class RiskLevel(StrEnum):
    SAFE = "SAFE"
    WARNING = "WARNING"
    DANGER = "DANGER"
    LIQUIDATION = "LIQUIDATION"


class FuturesOrderStatus(StrEnum):
    PENDING = "PENDING"
    OPEN = "OPEN"
    PARTIAL = "PARTIAL"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


@dataclass
class FuturesPosition:
    symbol: str
    position_side: Literal["LONG", "SHORT"]
    position_amt: float
    entry_price: float
    mark_price: float
    unrealized_pnl: float
    realized_pnl: float = 0.0
    margin_used: float = 0.0
    leverage: int = 20
    liquidation_price: float = 0.0
    maintenance_margin_rate: float = 0.005
    open_order_qty: float = 0.0

    @property
    def notional(self) -> float:
        return abs(self.position_amt) * self.mark_price

    @property
    def margin_ratio(self) -> float:
        if self.margin_used == 0:
            return 999.0
        maint = self.notional * self.maintenance_margin_rate
        return self.margin_used / maint if maint > 0 else 999.0

    @property
    def risk_level(self) -> RiskLevel:
        r = self.margin_ratio
        if r <= 1.0:
            return RiskLevel.LIQUIDATION
        if r <= 1.2:
            return RiskLevel.DANGER
        if r <= 2.0:
            return RiskLevel.WARNING
        return RiskLevel.SAFE


@dataclass
class MarginState:
    total_balance: float = 0.0
    available_balance: float = 0.0
    total_unrealized_pnl: float = 0.0
    total_realized_pnl: float = 0.0
    margin_used: float = 0.0
    margin_ratio: float = 999.0
    risk_level: RiskLevel = RiskLevel.SAFE
    last_update_ts: float = 0.0

    @classmethod
    def from_api_response(cls, balance_data: list[dict], positions_data: list[dict], ts: float) -> "MarginState":
        usdt = next((b for b in balance_data if b.get("asset") == "USDT"), {})
        total = float(usdt.get("balance", 0))
        avail = float(usdt.get("availableBalance", 0))

        margin_used = 0.0
        unrealized = 0.0
        worst_ratio = 999.0

        for p in positions_data:
            amt = float(p.get("positionAmt", 0))
            if abs(amt) > 0:
                entry = float(p.get("entryPrice", 1))
                mark = float(p.get("markPrice", entry))
                lev = float(p.get("leverage", 20))
                notional = abs(amt) * mark
                margin = abs(amt) * entry / lev if lev > 0 else 0
                maint = notional * 0.005
                ratio = margin / maint if maint > 0 else 999.0
                worst_ratio = min(worst_ratio, ratio)
                margin_used += margin
                unrealized += float(p.get("unrealizedProfit", 0))

        risk = RiskLevel.SAFE
        if worst_ratio <= 1.0:
            risk = RiskLevel.LIQUIDATION
        elif worst_ratio <= 1.2:
            risk = RiskLevel.DANGER
        elif worst_ratio <= 2.0:
            risk = RiskLevel.WARNING

        return cls(
            total_balance=total,
            available_balance=avail,
            total_unrealized_pnl=unrealized,
            total_realized_pnl=unrealized,
            margin_used=margin_used,
            margin_ratio=worst_ratio,
            risk_level=risk,
            last_update_ts=ts,
        )


@dataclass
class LiquidationCircuit:
    emergency_stop_triggered: bool = False
    daily_realized_pnl: float = 0.0
    daily_trades: int = 0
    last_reset_date: str = ""
    paused_until: Optional[float] = None
    consecutive_fetch_failures: int = 0
    max_fetch_failures: int = 3

    def check_stop(self, dummy: float = 0.0) -> bool:
        if self.emergency_stop_triggered:
            return True
        if self.paused_until is not None and time.time() < self.paused_until:
            return True
        if self.consecutive_fetch_failures >= self.max_fetch_failures:
            self.emergency_stop_triggered = True
            return True
        return False

    def record_trade(self, realized_pnl: float, emergency_stop: float = -20.0, cooldown: float = 86400.0):
        self.daily_realized_pnl += realized_pnl
        self.daily_trades += 1
        if self.daily_realized_pnl <= emergency_stop:
            self.emergency_stop_triggered = True
            self.paused_until = time.time() + cooldown

    logger = logging.getLogger("allocator")

    def reset_if_new_day(self, emergency_stop: float = -20.0, cooldown: float = 86400.0):
        today = datetime.utcnow().strftime("%Y-%m-%d")
        if self.last_reset_date != today:
            self.daily_realized_pnl = 0.0
            self.daily_trades = 0
            self.last_reset_date = today
            if self.paused_until is not None and time.time() >= self.paused_until:
                self.emergency_stop_triggered = False
                self.paused_until = None
                logger.info("Circuit breaker reset — new day, resuming trading")
            elif self.paused_until:
                remaining = self.paused_until - time.time()
                logger.info(f"Circuit breaker in cooldown — resume in {remaining / 3600:.1f}h")

    def record_fetch_failure(self):
        self.consecutive_fetch_failures += 1

    def record_fetch_success(self):
        self.consecutive_fetch_failures = 0

    def can_trade(self) -> tuple[bool, str]:
        if self.check_stop():
            if self.paused_until:
                remaining = self.paused_until - time.time()
                return False, f"Emergency stop. Resume in {remaining / 3600:.1f}h"
            return False, "Emergency stop triggered"
        return True, ""


@dataclass
class FuturesOrder:
    client_order_id: str
    exchange_order_id: Optional[str] = None
    symbol: str = ""
    side: Literal["BUY", "SELL"] = "BUY"
    position_side: Literal["LONG", "SHORT", "BOTH"] = "BOTH"
    order_type: Literal["MARKET", "LIMIT", "STOP", "TAKE_PROFIT"] = "MARKET"
    quantity: float = 0.0
    price: Optional[float] = None
    reduce_only: bool = False
    leverage: int = 20
    time_in_force: str = "GTC"
    requested_qty: float = 0.0
    filled_qty: float = 0.0
    avg_fill_price: float = 0.0
    status: FuturesOrderStatus = FuturesOrderStatus.PENDING
    stop_price: Optional[float] = None
    submitted_at: Optional[datetime] = None
    last_update: Optional[datetime] = None
    error: Optional[str] = None

    @property
    def is_closed(self) -> bool:
        return self.status in {FuturesOrderStatus.FILLED, FuturesOrderStatus.CANCELLED, FuturesOrderStatus.REJECTED}


@dataclass
class TradeExitReason(StrEnum):
    TAKE_PROFIT = "TAKE_PROFIT"
    STOP_LOSS = "STOP_LOSS"
    MANUAL_CLOSE = "MANUAL_CLOSE"
    LIQUIDATION = "LIQUIDATION"
    TIMEOUT = "TIMEOUT"
    PARTIAL_CLOSE = "PARTIAL_CLOSE"


@dataclass
class TradeRecord:
    """Complete trade record for performance tracking."""
    symbol: str
    side: OrderSide  # BUY/SELL for spot, LONG/SHORT for futures interpretation
    quantity: float  # Position size (always positive)
    entry_price: float
    exit_price: float
    entry_time: datetime
    exit_time: datetime
    pnl: float  # Profit and loss in quote currency (USDT)
    exit_reason: TradeExitReason
    confidence: float  # Confidence in exit reason classification (0.0-1.0)
    regime_at_entry: int  # Regime when trade entered
    regime_at_exit: int  # Regime when trade exited
    holding_period_seconds: float  # Duration of trade in seconds
    commission: float = 0.0  # Trading fees
    slippage: float = 0.0  # Slippage cost
    is_synthetic: bool = False  # Whether trade was in synthetic mode
    trade_id: str = ""  # Unique identifier for the trade


@dataclass
class PerformanceMetrics:
    """Aggregated performance statistics."""
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    win_rate: float = 0.0
    gross_profit: float = 0.0
    gross_loss: float = 0.0
    net_profit: float = 0.0
    profit_factor: float = 0.0
    expectancy: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    largest_win: float = 0.0
    largest_loss: float = 0.0
    avg_holding_time: float = 0.0
    sharpe_ratio: Optional[float] = None
    sortino_ratio: Optional[float] = None
    max_drawdown: float = 0.0
    calmar_ratio: Optional[float] = None
    current_streak: int = 0  # Current consecutive wins/losses (+ for wins, - for losses)
    max_streak: int = 0  # Maximum consecutive wins/losses
    last_updated: datetime = Field(default_factory=datetime.utcnow)
    sample_size_adequate: bool = False  # Whether we have enough data for statistical significance
    confidence_interval_lower: float = 0.0  # 95% CI lower bound for win rate
    confidence_interval_upper: float = 0.0  # 95% CI upper bound for win rate


@dataclass
class PositionState:
    """Tracks the state of an open position for partial fill handling."""
    symbol: str
    quantity: float  # Total position quantity (always positive)
    side: PositionSide  # LONG or SHORT
    avg_entry_price: float  # Volume-weighted average entry price
    entry_times: list[datetime]  # Timestamps of each entry partial
    entry_quantities: list[float]  # Quantities of each entry partial
    realized_quantity: float = 0.0  # Quantity that has been closed
    realized_pnl: float = 0.0  # P&L from closed portion
    unrealized_pnl: float = 0.0  # Current unrealized P&L
    stop_loss: float = 0.0  # Stop loss price level
    take_profit: float = 0.0  # Take profit price level
    trade_id: str = ""  # Associated trade ID for grouping

    def add_entry(self, quantity: float, price: float, timestamp: datetime):
        """Add to position (increase size)."""
        self.quantity += quantity
        self.entry_times.append(timestamp)
        self.entry_quantities.append(quantity)
        # Recalculate volume-weighted average price
        total_value = sum(p * q for p, q in zip([self.avg_entry_price] * len(self.entry_quantities)[:-1] + [price], self.entry_quantities))
        total_quantity = sum(self.entry_quantities)
        self.avg_entry_price = total_value / total_quantity if total_quantity > 0 else 0.0

    def reduce_position(self, quantity: float, price: float, timestamp: datetime) -> float:
        """
        Reduce position size (close portion).
        Returns the realized P&L from the closed portion.
        """
        if quantity > self.quantity:
            quantity = self.quantity  # Can't close more than we have
            
        # Calculate P&L for the closed portion using FIFO
        qty_to_close = quantity
        realized_pnl = 0.0
        
        # Process entries in FIFO order
        i = 0
        while qty_to_close > 0 and i < len(self.entry_quantities):
            available_qty = self.entry_quantities[i]
            entry_price = self._get_entry_price_at_index(i)  # Would need to store entry prices per entry
            
            if available_qty <= qty_to_close:
                # Close this entire entry
                qty_to_close -= available_qty
                realized_pnl += self._calculate_partial_pnl(available_qty, entry_price, price, self.side)
                i += 1
            else:
                # Partially close this entry
                self.entry_quantities[i] -= qty_to_close
                realized_pnl += self._calculate_partial_pnl(qty_to_close, entry_price, price, self.side)
                qty_to_close = 0
                
        # Update remaining quantities
        self.quantity -= quantity
        self.realized_quantity += quantity
        self.realized_pnl += realized_pnl
        
        # Remove fully consumed entries
        self.entry_quantities = [q for q in self.entry_quantities if q > 0]
        self.entry_times = self.entry_times[:len(self.entry_quantities)]
        
        return realized_pnl
    
    def _get_entry_price_at_index(self, index: int) -> float:
        """Get entry price for a specific entry (simplified - would need to store per-entry prices)."""
        # For now, return average - in production would store per-entry prices
        return self.avg_entry_price
    
    def _calculate_partial_pnl(self, quantity: float, entry_price: float, exit_price: float, side: PositionSide) -> float:
        """Calculate P&L for a partial position close."""
        if side == PositionSide.LONG:
            return quantity * (exit_price - entry_price)
        else:  # SHORT
            return quantity * (entry_price - exit_price)


# Global performance tracker instance (will be set in loop_controller)
_performance_tracker = None


def get_performance_tracker():
    """Get the global performance tracker instance."""
    global _performance_tracker
    return _performance_tracker


def set_performance_tracker(tracker):
    """Set the global performance tracker instance."""
    global _performance_tracker
    _performance_tracker = tracker


# Utility functions for performance calculations
def calculate_win_rate(wins: int, total: int) -> float:
    """Calculate win rate as percentage."""
    return (wins / total * 100) if total > 0 else 0.0


def calculate_profit_factor(gross_profit: float, gross_loss: float) -> float:
    """Calculate profit factor (gross profit / gross loss)."""
    return (gross_profit / abs(gross_loss)) if gross_loss != 0 else 0.0


def calculate_expectancy(win_rate: float, avg_win: float, avg_loss: float) -> float:
    """Calculate expectancy: (win_rate * avg_win) + ((1-win_rate) * avg_loss)."""
    win_prob = win_rate / 100.0
    loss_prob = 1.0 - win_prob
    return (win_prob * avg_win) + (loss_prob * avg_loss)


def calculate_confidence_interval(wins: int, total: int, confidence: float = 0.95) -> tuple[float, float]:
    """
    Calculate Wilson score interval for binomial proportion.
    Returns (lower_bound, upper_bound) as percentages (0-100).
    """
    if total == 0:
        return (0.0, 0.0)
    
    from scipy import stats
    import math
    
    p = wins / total
    z = stats.norm.ppf(1 - (1 - confidence) / 2)
    
    denominator = 1 + z**2 / total
    centre = (p + z**2 / (2 * total)) / denominator
    half_width = z * math.sqrt((p * (1 - p) + z**2 / (4 * total)) / total) / denominator
    
    lower = max(0.0, (centre - half_width) * 100)
    upper = min(100.0, (centre + half_width) * 100)
    
    return (lower, upper)


def is_sample_size_adequate(total_trades: int, min_trades: int = 20) -> bool:
    """Check if we have sufficient trades for statistical significance."""
    return total_trades >= min_trades
