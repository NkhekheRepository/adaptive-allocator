"""L7: Execution engine with stochastic fill/slippage model, dampening, and futures trading."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, Optional

import numpy as np

from ...core.types import (
    AllocationVector,
    BeliefState,
    CalibratedEdge,
    FuturesOrder,
    FuturesOrderStatus,
    LivePrice,
    OrderSide,
    OrderType,
    RealizedExecution,
)


@dataclass
class DampeningEngine:
    cooldown_seconds: int = 30
    impact_cost: float = 0.0005
    belief_decay_alpha: float = 0.85
    regime_hysteresis_ticks: int = 5
    last_trade_ts: dict[str, float] = field(default_factory=dict)
    regime_history: list[int] = field(default_factory=list)
    signal_weights: np.ndarray = field(default=None)

    @classmethod
    def create(cls, cooldown_seconds: int = 30, impact_cost: float = 0.0005, belief_decay_alpha: float = 0.85, regime_hysteresis_ticks: int = 5):
        return cls(cooldown_seconds=cooldown_seconds, impact_cost=impact_cost, belief_decay_alpha=belief_decay_alpha, regime_hysteresis_ticks=regime_hysteresis_ticks)

    def apply(
        self,
        target: AllocationVector,
        regime: int,
        regime_confidence: float,
        current_time: float,
    ) -> AllocationVector:
        weights = target.weights.copy()
        dampened = np.zeros_like(weights)

        for i in range(len(weights)):
            sym = target.symbols[i]
            last_ts = self.last_trade_ts.get(sym, 0.0)

            if current_time - last_ts < self.cooldown_seconds:
                continue

            dampened[i] = weights[i]

        self.regime_history.append(regime)
        if len(self.regime_history) > self.regime_hysteresis_ticks:
            self.regime_history.pop(0)

        if len(self.regime_history) >= self.regime_hysteresis_ticks:
            recent = self.regime_history[-self.regime_hysteresis_ticks:]
            if len(set(recent)) > 1 and regime in {2, 3}:
                dampened *= regime_confidence * 0.5

        max_single = max(abs(w) for w in dampened) if any(dampened) else 0.0
        if max_single > 0.05:
            scale = 0.05 / max_single
            dampened *= scale

        target.weights = dampened
        return target

    def record_trade(self, symbol: str, timestamp: float):
        self.last_trade_ts[symbol] = timestamp

    def decay_signals(self, signal: np.ndarray) -> np.ndarray:
        if self.signal_weights is None:
            self.signal_weights = signal
        else:
            self.signal_weights = self.belief_decay_alpha * self.signal_weights + (1 - self.belief_decay_alpha) * signal
        return self.signal_weights


@dataclass
class ExecutionEngine:
    sigmoid_k: float = 100.0
    sigmoid_depth_frac: float = 0.1
    slippage_vol_multiplier: float = 2.0
    partial_fill_prob: float = 0.3
    market_impact_coef: float = 0.0001
    adverse_selection_prob: float = 0.1
    queue_wait_base_ms: float = 50.0
    max_slippage_bps: float = 50.0

    @classmethod
    def create(cls, **kwargs):
        return cls(**kwargs)

    def simulate_fill(
        self,
        qty: float,
        live_price: LivePrice,
        vol_state: float,
        latency_ms: float = 100.0,
    ) -> RealizedExecution:
        mid = live_price.mid
        spread = live_price.ask - live_price.bid
        depth = (live_price.bid + live_price.ask) / 2 * self.sigmoid_depth_frac

        fill_prob = self._sigmoid(self.sigmoid_k, qty, depth)
        random_draw = np.random.random()
        realized_qty = qty if random_draw < fill_prob else qty * self.partial_fill_prob * random_draw
        realized_qty = max(0.0, realized_qty)

        slippage_vol = vol_state * self.slippage_vol_multiplier
        slippage_raw = np.random.normal(spread / 2, slippage_vol)
        slippage_bps = (slippage_raw / mid) * 10000
        slippage_bps = np.clip(slippage_bps, -self.max_slippage_bps, self.max_slippage_bps)
        slippage = (slippage_bps / 10000) * mid

        adverse_selection = bool(np.random.random() < self.adverse_selection_prob and vol_state > 0.05)

        return RealizedExecution(
            requested_qty=qty,
            realized_qty=realized_qty,
            avg_fill_price=mid + slippage,
            slippage=slippage,
            fill_time=datetime.utcnow(),
            execution_latency_ms=latency_ms + self.queue_wait_base_ms,
            adverse_selection_flag=adverse_selection,
            dampened=False,
        )

    def _sigmoid(self, k: float, qty: float, depth: float) -> float:
        return 1.0 / (1.0 + np.exp(k * (qty / depth - 1.0)))

    def market_impact(self, qty: float, vol: float, avg_depth: float) -> float:
        return self.market_impact_coef * (qty / avg_depth) * (1 + vol * 10)


@dataclass
class OrderManager:
    max_retries: int = 5
    retry_backoff_base: float = 2.0
    max_backoff_seconds: float = 30.0
    stale_threshold_seconds: float = 30.0
    trade_threshold: float = 0.001
    binance_rest = None

    @classmethod
    def create(cls, max_retries: int = 5):
        return cls(max_retries=max_retries)

    async def submit_ioc(
        self,
        client: any,
        symbol: str,
        qty: float,
        side: OrderSide,
        price: Optional[float] = None,
    ) -> dict:
        try:
            result = await client.place_order(
                symbol=symbol,
                side=side.value,
                type="IOC",
                quantity=str(qty),
                price=str(price) if price else None,
            )
            return {"status": "success", "order_id": result.get("orderId", ""), "filled_qty": float(result.get("executedQty", 0))}
        except Exception as e:
            return {"status": "error", "error": str(e)}

    async def resubmit_stale(
        self,
        client: any,
        order: dict,
        live_price: LivePrice,
    ) -> dict:
        sym = order.get("symbol", "")
        remaining = float(order.get("remaining_qty", 0))
        side = order.get("side", "BUY")
        price = live_price.bid if side == "BUY" else live_price.ask
        return await self.submit_ioc(client, sym, remaining, OrderSide(side), price)

    async def cancel_order(self, client: any, order_id: str) -> dict:
        try:
            result = await client.cancel_order(order_id=order_id)
            return {"status": "success", "order_id": result.get("orderId", order_id)}
        except Exception as e:
            return {"status": "error", "error": str(e)}

    def is_stale(self, submitted_ts: float, current_ts: float) -> bool:
        return (current_ts - submitted_ts) > self.stale_threshold_seconds


import logging
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...layers.l1_ingestion.binance_ws import BinanceFuturesREST

logger = logging.getLogger("allocator")


class LeverageManager:
    rest: "BinanceFuturesREST"
    symbol_leverage: dict[str, int]
    initialized: bool

    def __init__(self, rest: "BinanceFuturesREST", symbols: list[str], default_leverage: int = 20):
        self.rest = rest
        self.symbol_leverage = {s: default_leverage for s in symbols}
        self.initialized = False

    @classmethod
    def create(cls, rest: "BinanceFuturesREST", symbols: list[str], default_leverage: int = 20):
        return cls(rest=rest, symbols=symbols, default_leverage=default_leverage)

    async def set_all_leverage(self, symbols: list[str], leverage: int, force: bool = False) -> dict:
        results = {}
        for sym in symbols:
            try:
                if not force:
                    positions = await self.rest.get_positions()
                    open_pos = [p for p in positions if abs(float(p.get("positionAmt", 0))) > 0 and p.get("symbol") == sym]
                    if open_pos:
                        logger.warning(f"Open positions on {sym} — leverage change may affect margin")
                result = await self.rest.set_leverage(sym, leverage)
                self.symbol_leverage[sym] = leverage
                results[sym] = {"status": "ok", "leverage": leverage}
            except Exception as e:
                results[sym] = {"status": "error", "error": str(e)}
                logger.error(f"Failed to set leverage {leverage}x on {sym}: {e}")
        self.initialized = True
        return results

    async def verify(self, symbols: list[str]) -> dict:
        positions = await self.rest.get_positions()
        current = {}
        for sym in symbols:
            matching = [p for p in positions if p.get("symbol") == sym and abs(float(p.get("positionAmt", 0))) > 0]
            if matching:
                current[sym] = int(matching[0].get("leverage", 20))
            else:
                current[sym] = self.symbol_leverage.get(sym, 20)
        return current


class FuturesOrderManager:
    rest: "BinanceFuturesREST"
    max_retries: int

    def __init__(self, rest: "BinanceFuturesREST", max_retries: int = 3):
        self.rest = rest
        self.max_retries = max_retries

    @classmethod
    def create(cls, rest: "BinanceFuturesREST", max_retries: int = 3):
        return cls(rest=rest, max_retries=max_retries)

    async def submit_market(self, symbol: str, side: Literal["BUY", "SELL"],
                            quantity: float, reduce_only: bool = False,
                            position_side: str = "BOTH") -> FuturesOrder:
        order = FuturesOrder(
            client_order_id=f"{symbol}_{int(time.time() * 1000)}",
            symbol=symbol, side=side, position_side=position_side,
            order_type="MARKET", quantity=quantity, reduce_only=reduce_only,
            requested_qty=quantity,
            submitted_at=datetime.utcnow(), last_update=datetime.utcnow(),
        )
        for attempt in range(self.max_retries):
            try:
                result = await self.rest.place_order(
                    symbol=symbol, side=side, order_type="MARKET",
                    quantity=quantity, reduce_only=reduce_only,
                    position_side=position_side,
                    client_order_id=order.client_order_id,
                )
                order.exchange_order_id = str(result.get("orderId", ""))
                order.filled_qty = float(result.get("executedQty", 0))
                order.avg_fill_price = float(result.get("avgPrice", 0))
                if order.filled_qty >= quantity:
                    order.status = FuturesOrderStatus.FILLED
                elif order.filled_qty > 0:
                    order.status = FuturesOrderStatus.PARTIAL
                else:
                    order.status = FuturesOrderStatus.CANCELLED
                return order
            except Exception as e:
                order.error = str(e)
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(0.5 * (2 ** attempt))
                else:
                    order.status = FuturesOrderStatus.REJECTED
        return order

    async def submit_limit_ioc(self, symbol: str, side: Literal["BUY", "SELL"],
                              quantity: float, price: float,
                              reduce_only: bool = False) -> FuturesOrder:
        order = FuturesOrder(
            client_order_id=f"{symbol}_{int(time.time() * 1000)}",
            symbol=symbol, side=side, order_type="LIMIT",
            quantity=quantity, price=price, reduce_only=reduce_only,
            time_in_force="IOC", requested_qty=quantity,
            submitted_at=datetime.utcnow(), last_update=datetime.utcnow(),
        )
        try:
            result = await self.rest.place_order(
                symbol=symbol, side=side, order_type="LIMIT",
                quantity=quantity, price=price, reduce_only=reduce_only,
                time_in_force="IOC",
                client_order_id=order.client_order_id,
            )
            order.exchange_order_id = str(result.get("orderId", ""))
            order.filled_qty = float(result.get("executedQty", 0))
            order.avg_fill_price = float(result.get("avgPrice", 0))
            order.status = FuturesOrderStatus.FILLED if order.filled_qty >= quantity else FuturesOrderStatus.CANCELLED
            return order
        except Exception as e:
            order.error = str(e)
            order.status = FuturesOrderStatus.REJECTED
            return order

    async def submit_stop(self, symbol: str, side: Literal["BUY", "SELL"],
                          quantity: float, stop_price: float,
                          reduce_only: bool = True) -> FuturesOrder:
        order = FuturesOrder(
            client_order_id=f"{symbol}_stop_{int(time.time() * 1000)}",
            symbol=symbol, side=side, order_type="STOP",
            quantity=quantity, stop_price=stop_price, reduce_only=reduce_only,
            requested_qty=quantity,
            submitted_at=datetime.utcnow(), last_update=datetime.utcnow(),
        )
        try:
            result = await self.rest.place_order(
                symbol=symbol, side=side, order_type="STOP",
                quantity=quantity, stop_price=stop_price,
                reduce_only=reduce_only,
                client_order_id=order.client_order_id,
            )
            order.exchange_order_id = str(result.get("orderId", ""))
            order.status = FuturesOrderStatus.OPEN
            return order
        except Exception as e:
            order.error = str(e)
            order.status = FuturesOrderStatus.REJECTED
            return order

    async def submit_take_profit(self, symbol: str, side: Literal["BUY", "SELL"],
                                 quantity: float, tp_price: float,
                                 reduce_only: bool = True) -> FuturesOrder:
        order = FuturesOrder(
            client_order_id=f"{symbol}_tp_{int(time.time() * 1000)}",
            symbol=symbol, side=side, order_type="TAKE_PROFIT",
            quantity=quantity, stop_price=tp_price, reduce_only=reduce_only,
            requested_qty=quantity,
            submitted_at=datetime.utcnow(), last_update=datetime.utcnow(),
        )
        try:
            result = await self.rest.place_order(
                symbol=symbol, side=side, order_type="TAKE_PROFIT",
                quantity=quantity, stop_price=tp_price,
                reduce_only=reduce_only,
                client_order_id=order.client_order_id,
            )
            order.exchange_order_id = str(result.get("orderId", ""))
            order.status = FuturesOrderStatus.OPEN
            return order
        except Exception as e:
            order.error = str(e)
            order.status = FuturesOrderStatus.REJECTED
            return order

    async def cancel_all(self, symbol: str) -> bool:
        try:
            await self.rest.cancel_all_orders(symbol)
            return True
        except Exception as e:
            logger.error(f"Cancel all orders failed for {symbol}: {e}")
            return False

    async def close_position(self, symbol: str, current_side: Literal["LONG", "SHORT"],
                              current_qty: float) -> FuturesOrder:
        opposite = "SELL" if current_side == "LONG" else "BUY"
        return await self.submit_market(symbol, opposite, abs(current_qty),
                                        reduce_only=True, position_side="BOTH")
