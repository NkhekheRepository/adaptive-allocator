"""L10: Asynchronous concurrent loop controller and orchestrator."""

from __future__ import annotations

import asyncio
import signal
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import numpy as np
from numpy.random import default_rng

from ..core.types import (
    AllocationVector,
    BeliefState,
    BootstrapManager,
    BootstrapPhase,
    CalibratedEdge,
    FeatureVector,
    FillEvent,
    FuturesOrder,
    FuturesOrderStatus,
    LivePrice,
    MarginState,
    MarketTick,
    Order,
    OrderEvent,
    OrderSide,
    OrderStatus,
    PositionLedger,
    PositionSide,
    RealizedExecution,
    RiskLevel,
    SharedExecutionState,
    PerformanceMetrics,
    TradeRecord,
    TradeExitReason,
    calculate_confidence_interval,
    is_sample_size_adequate,
)
from ..layers.l1_ingestion.binance_ws import BinanceREST, BinanceWebSocket, MarketDataIngestion
from ..layers.l1_ingestion.binance_ws import (
    BinanceFuturesREST,
    BinanceFuturesWebSocket,
    BinanceFuturesMarketStream,
    ListenKeyManager,
)
from ..layers.l2_state_estimation.kalman_filter import HybridFilter
from ..layers.l3_microstructure.feature_engine import MicrostructureFeatureEngine
from ..layers.l4_regime.hmm_regime import RegimeInference
from ..layers.l5_calibration.calibration_engine import CalibrationEngine
from ..layers.l6_optimization.constrained_optimizer import ConstrainedOptimizer, RiskConstraints
from ..layers.l7_execution.execution_engine import DampeningEngine, ExecutionEngine, OrderManager
from ..layers.l7_execution.execution_engine import LeverageManager, FuturesOrderManager
from ..layers.l8_feedback.impact_feedback import FeedbackLoop
from ..layers.l9_learning.drift_detector import IncrementalUpdater, RetrainTrigger


@dataclass
class OrderTracker:
    orders: dict[str, Order] = field(default_factory=dict)
    symbol_index: dict[str, list[str]] = field(default_factory=dict)
    new_fills: list[FillEvent] = field(default_factory=list)
    _order_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _alloc_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def on_event(self, event: str, data: dict):
        async with self._order_lock:
            cid = data.get("client_order_id", "")
            if cid not in self.orders:
                return
            order = self.orders[cid]
            status = order.status

            if status == OrderStatus.PENDING:
                if event == "acked":
                    order.status = OrderStatus.OPEN
            elif status == OrderStatus.OPEN:
                if event == "partial_fill":
                    order.status = OrderStatus.PARTIAL
                elif event == "filled":
                    order.status = OrderStatus.FILLED
                elif event == "cancelled":
                    order.status = OrderStatus.CANCELLED
                elif event == "expired":
                    order.status = OrderStatus.EXPIRED
            elif status == OrderStatus.PARTIAL:
                if event == "partial_fill":
                    pass
                elif event == "filled":
                    order.status = OrderStatus.FILLED
                elif event == "cancelled":
                    order.status = OrderStatus.CANCELLED

            order.last_update = datetime.utcnow()

            if event in {"partial_fill", "filled"} and "fill" in data:
                fill = data["fill"]
                order.filled_qty += fill.qty
                order.remaining_qty = order.requested_qty - order.filled_qty
                order.prices.append(fill.price)
                order.avg_fill_price = sum(order.prices) / len(order.prices)
                self.new_fills.append(fill)

    async def sync_with_exchange(self, rest_client: Optional[any]):
        if rest_client is None:
            return
        async with self._order_lock:
            for cid, order in list(self.orders.items()):
                if order.status in {OrderStatus.OPEN, OrderStatus.PARTIAL}:
                    try:
                        state = await rest_client.query_order(cid)
                        if state:
                            await self.on_event("acked", {"client_order_id": cid, **state})
                    except Exception:
                        pass

    def net_position_all(self, symbols: list[str]) -> np.ndarray:
        positions = np.zeros(len(symbols))
        for i, sym in enumerate(symbols):
            for order in self.orders.values():
                if order.symbol == sym and order.status in {OrderStatus.OPEN, OrderStatus.PARTIAL}:
                    sign = 1 if order.side == OrderSide.BUY else -1
                    positions[i] += sign * (order.requested_qty - order.filled_qty)
        return positions

    def stale_orders(self, max_age_seconds: float) -> list[str]:
        now = datetime.utcnow().timestamp()
        return [
            cid for cid, o in self.orders.items()
            if o.status in {OrderStatus.OPEN, OrderStatus.PARTIAL}
            and (now - o.last_update.timestamp()) > max_age_seconds
        ]

    def pop_new_fills(self) -> list[FillEvent]:
        fills = self.new_fills.copy()
        self.new_fills.clear()
        return fills

    async def submit(self, order: Order):
        async with self._order_lock:
            self.orders[order.client_order_id] = order
            sym = order.symbol
            if sym not in self.symbol_index:
                self.symbol_index[sym] = []
            self.symbol_index[sym].append(order.client_order_id)


@dataclass
class AdaptiveAllocator:
    symbols: list[str]
    n_assets: int
    config: any
    layer_config: any

    shared: SharedExecutionState
    order_tracker: OrderTracker
    position_ledger: PositionLedger
    bootstrap: BootstrapManager
    dampening: DampeningEngine
    execution: ExecutionEngine
    order_manager: OrderManager
    feedback: FeedbackLoop
    incremental_updater: IncrementalUpdater
    retrain_trigger: RetrainTrigger

    filter_hybrid: HybridFilter
    features: MicrostructureFeatureEngine
    regime_inference: RegimeInference
    calibration: CalibrationEngine
    optimizer: ConstrainedOptimizer

    running: bool = False
    logger: any = field(default_factory=lambda: __import__("logging").getLogger("allocator"))

    observability: Optional[any] = None
    snapshot_store: Optional[any] = None
    ingestion: Optional[MarketDataIngestion] = None
    ws_connected: asyncio.Event = field(default_factory=asyncio.Event)

    decision_interval: int = 60
    execution_poll_interval: int = 2
    max_stale_age: int = 30

    futures_rest: Optional[BinanceFuturesREST] = None
    futures_ws: Optional[BinanceFuturesWebSocket] = None
    futures_market_stream: Optional[BinanceFuturesMarketStream] = None
    listen_key_mgr: Optional[ListenKeyManager] = None
    futures_config: Optional[any] = None
    futures_positions: dict[str, PositionState] = field(default_factory=dict)
    margin_state: Optional[MarginState] = None
    liquidation_circuit: Optional[any] = None
    daily_pnl: float = 0.0
    daily_pnl_date: Optional[str] = None
    futures_cache: dict = field(default_factory=dict)
    order_book_state: dict = field(default_factory=dict)
    ticks: dict = field(default_factory=dict)
    futures_api_failures: int = 0
    synthetic_phase_on: bool = True
    _futures_rng: any = field(default_factory=lambda: default_rng(42))
    _futures_sltp_placed: set = field(default_factory=set)
    _market_stream_connected: bool = False
    _pending_entries: dict[str, dict] = field(default_factory=dict)  # Track entry prices for P&L calculation
    performance_metrics: PerformanceMetrics = field(default_factory=PerformanceMetrics)
    position_history: list[TradeRecord] = field(default_factory=list)  # Closed trades history
    _position_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _user_stream_connected: bool = False

    @classmethod
    def create(cls, symbols: list[str], config: any, layer_config: any, exchange_config: any = None):
        n = len(symbols)
        risk = RiskConstraints(
            max_leverage=config.max_leverage,
            max_per_asset=config.max_per_asset,
            min_per_asset=config.min_per_asset,
            max_drawdown=config.max_drawdown,
        )
        return cls(
            symbols=symbols,
            n_assets=n,
            config=config,
            layer_config=layer_config,
            shared=SharedExecutionState(symbols=symbols),
            order_tracker=OrderTracker(),
            position_ledger=PositionLedger(),
            bootstrap=BootstrapManager(
                min_real_trades=config.min_real_trades,
                synthetic_confidence_start=config.synthetic_confidence_start,
                synthetic_confidence_end=config.synthetic_confidence_end,
                max_exposure_synthetic=config.max_exposure_synthetic,
                max_exposure_real=config.max_exposure_real,
            ),
            dampening=DampeningEngine.create(
                cooldown_seconds=config.cooldown_seconds,
                impact_cost=config.impact_regularization,
                belief_decay_alpha=config.belief_decay_alpha,
                regime_hysteresis_ticks=config.regime_hysteresis_ticks,
            ),
            execution=ExecutionEngine.create(),
            order_manager=OrderManager.create(),
            feedback=FeedbackLoop.create(),
            incremental_updater=IncrementalUpdater.create(n),
            retrain_trigger=RetrainTrigger.create(),
            filter_hybrid=HybridFilter.create(
                n_assets=n,
                stability_high=layer_config.stability_threshold_high,
                stability_low=layer_config.stability_threshold_low,
                num_particles=layer_config.num_particles,
            ),
            features=MicrostructureFeatureEngine.create(symbols=symbols),
            regime_inference=RegimeInference.create(
                n_assets=n,
                n_states=layer_config.hidden_states,
                window_size=layer_config.hmm_window_ticks,
                manifold_dim=layer_config.manifold_dim,
            ),
            calibration=CalibrationEngine.create(
                method=layer_config.calibration_method,
                recalibrate_every=layer_config.recalibrate_every,
            ),
            optimizer=ConstrainedOptimizer.create(
                symbols=symbols,
                risk_constraints=risk,
                risk_aversion=config.risk_aversion,
                tcost_lambda=config.tcost_lambda,
                impact_regularization=config.impact_regularization,
                solver=layer_config.solver,
            ),
            decision_interval=layer_config.decision_interval_seconds,
            execution_poll_interval=layer_config.execution_poll_seconds,
            max_stale_age=layer_config.max_stale_age_seconds,
            ingestion=MarketDataIngestion.create(
                symbols=symbols,
                ws_url=exchange_config.ws_url if exchange_config else "wss://stream.binance.com:9443/ws",
                rest_url=exchange_config.rest_url if exchange_config else "https://testnet.binance.vision/api/v3",
                api_key=exchange_config.api_key if exchange_config else "",
                api_secret=exchange_config.api_secret if exchange_config else "",
            ) if exchange_config else None,
        )

    @classmethod
    def create_futures(cls, symbols: list[str], config: any, layer_config: any, futures_config: any):
        n = len(symbols)
        risk = RiskConstraints(
            max_leverage=1,
            max_per_asset=config.max_per_asset,
            min_per_asset=config.min_per_asset,
            max_drawdown=config.max_drawdown,
        )
        inst = cls(
            symbols=symbols,
            n_assets=n,
            config=config,
            layer_config=layer_config,
            shared=SharedExecutionState(symbols=symbols),
            order_tracker=OrderTracker(),
            position_ledger=PositionLedger(),
            bootstrap=BootstrapManager(
                min_real_trades=config.min_real_trades,
                synthetic_confidence_start=config.synthetic_confidence_start,
                synthetic_confidence_end=config.synthetic_confidence_end,
                max_exposure_synthetic=config.max_exposure_synthetic,
                max_exposure_real=config.max_exposure_real,
            ),
            dampening=DampeningEngine.create(
                cooldown_seconds=config.cooldown_seconds,
                impact_cost=config.impact_regularization,
                belief_decay_alpha=config.belief_decay_alpha,
                regime_hysteresis_ticks=config.regime_hysteresis_ticks,
            ),
            execution=ExecutionEngine.create(),
            order_manager=OrderManager.create(),
            feedback=FeedbackLoop.create(),
            incremental_updater=IncrementalUpdater.create(n),
            retrain_trigger=RetrainTrigger.create(),
            filter_hybrid=HybridFilter.create(
                n_assets=n,
                stability_high=layer_config.stability_threshold_high,
                stability_low=layer_config.stability_threshold_low,
                num_particles=layer_config.num_particles,
            ),
            features=MicrostructureFeatureEngine.create(symbols=symbols),
            regime_inference=RegimeInference.create(
                n_assets=n,
                n_states=layer_config.hidden_states,
                window_size=layer_config.hmm_window_ticks,
                manifold_dim=layer_config.manifold_dim,
            ),
            calibration=CalibrationEngine.create(
                method=layer_config.calibration_method,
                recalibrate_every=layer_config.recalibrate_every,
            ),
            optimizer=ConstrainedOptimizer.create(
                symbols=symbols,
                risk_constraints=risk,
                risk_aversion=config.risk_aversion,
                tcost_lambda=config.tcost_lambda,
                impact_regularization=config.impact_regularization,
                solver=layer_config.solver,
            ),
            decision_interval=futures_config.decision_interval,
            execution_poll_interval=futures_config.execution_poll_interval,
            max_stale_age=layer_config.max_stale_age_seconds,
            futures_config=futures_config,
        )
        inst.synthetic_phase_on = True
        inst._init_synthetic_state()
        return inst

    async def run(self, mode: str = "testnet"):
        self.running = True
        self.shared.loop_start_ts = time.time()
        self.logger.info(f"Starting adaptive allocator symbols={self.symbols} n_assets={self.n_assets} mode={mode}")

        ingestion_task = None
        if self.ingestion and mode not in ("synthetic", "replay"):
            ingestion_task = asyncio.create_task(self._ingestion_loop())
            self.ingestion.on_price_update = self._on_price_update
            await self.ingestion.start()
            self.ws_connected.set()
        elif mode in ("synthetic", "replay"):
            self.ws_connected.set()
            self._init_synthetic_state()

        decision_task = asyncio.create_task(self._decision_loop())
        execution_task = asyncio.create_task(self._execution_loop())
        api_task = asyncio.create_task(self._idle_loop())

        tasks = [decision_task, execution_task, api_task]
        if ingestion_task:
            tasks.append(ingestion_task)
        await asyncio.gather(*tasks)

    async def _ingestion_loop(self):
        if self.ingestion:
            try:
                await self.ingestion.start()
            except asyncio.CancelledError:
                pass
            except Exception as e:
                self.logger.error(f"Ingestion error: {e}")

    async def _on_price_update(self, tick: MarketTick):
        self.shared.live_prices[tick.symbol] = LivePrice(
            bid=tick.bid,
            ask=tick.ask,
            mid=tick.mid_price,
            timestamp=tick.timestamp,
        )

    def _init_synthetic_state(self):
        for sym in self.symbols:
            base = 50000.0 if "BTC" in sym else (3500.0 if "ETH" in sym else 100.0)
            self.shared.live_prices[sym] = LivePrice(
                bid=base - 0.5,
                ask=base + 0.5,
                mid=base,
                timestamp=datetime.utcnow(),
            )

    async def _decision_loop(self):
        while self.running:
            try:
                await self._make_decision()
                await asyncio.sleep(self.decision_interval)
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error(f"Decision loop error: {e}")

    async def _execution_loop(self):
        while self.running:
            try:
                await self._process_execution()
                await asyncio.sleep(self.execution_poll_interval)
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error(f"Execution loop error: {e}")

    async def _idle_loop(self):
        while self.running:
            await asyncio.sleep(1)

    async def _make_decision(self):
        self.shared.last_decision_ts = time.time()

        obs = self._get_observations()
        latent = self.filter_hybrid.get_state()

        returns = obs["mid_prices"] - self.filter_hybrid.rbp.kalman.mu[: self.n_assets]
        self.filter_hybrid.volatility.update(returns)

        features = self.features.extract(obs.get("order_books", {}), obs.get("ticks", {}), latent)
        self.shared.current_features = features

        regime_probs, regime_likelihoods, stability = self.regime_inference.infer(features.obi)

        regime = int(np.argmax(regime_probs))
        self.shared.current_regime = regime

        edge = self.calibration.calibrate(
            features=features,
            regime=regime,
            regime_stability=stability,
            regime_probs=regime_probs,
            regime_embedding=np.zeros(self.layer_config.manifold_dim),
        )

        expected_returns = self._compute_expected_returns(features, regime_probs, regime)

        inflight = self.order_tracker.net_position_all(self.symbols)
        max_exp = self.bootstrap.max_exposure()

        allocation = self.optimizer.optimize(
            regime_probs=regime_probs,
            expected_returns=expected_returns,
            inflight_positions=inflight,
            max_exposure=max_exp,
            regime=regime,
            regime_stability=stability,
        )

        damped = self.dampening.apply(
            target=allocation,
            regime=regime,
            regime_confidence=self.shared.regime_confidence,
            current_time=self.shared.last_decision_ts,
        )

        async with self.order_tracker._alloc_lock:
            self.shared.target_alloc = damped

        self.shared.last_decision_ts = time.time()
        self.logger.info(
            "Decision made",
            regime=regime,
            stability=stability,
            max_exposure=max_exp,
            weights={s: float(w) for s, w in zip(self.symbols, damped.weights)},
        )

    async def _process_execution(self):
        fills = self.order_tracker.pop_new_fills()
        for fill in fills:
            await self._on_fill(fill)

    async def _on_fill(self, fill: FillEvent):
        self.shared.last_fill_ts = time.time()
        self.position_ledger.apply_fill(fill)
        self.dampening.record_trade(fill.symbol, self.shared.last_fill_ts)

        self.feedback.impact.inject_into_kalman(
            self.filter_hybrid.rbp.get_state(),
            fill,
            self.symbols.index(fill.symbol),
            1.0,
        )

        self.optimizer.cov_model.update(
            np.array([fill.price]),
            self.shared.current_regime,
        )

        actual_return = fill.price
        predicted_return = fill.price
        if self.shared.current_features:
            self.retrain_trigger.check(
                actual_return=actual_return,
                predicted_return=predicted_return,
                features=self._features_from_obs({}),
                brier_score=self.calibration.brier.score(),
            )
            self.calibration.log_outcome(
                features=self.shared.current_features,
                regime=self.shared.current_regime,
                outcome=actual_return > predicted_return,
            )

        if self.retrain_trigger.should_retrain():
            self.logger.warning("Retrain triggered")
            self.retrain_trigger.reset()

    async def submit_order(self, symbol: str, qty: float, side: OrderSide, rest_client: any):
        client_order_id = f"{symbol}_{int(time.time() * 1000)}"
        order = Order(
            client_order_id=client_order_id,
            exchange_order_id=None,
            symbol=symbol,
            side=side,
            order_type=OrderStatus.PENDING,
            status=OrderStatus.PENDING,
            requested_qty=qty,
            filled_qty=0.0,
            remaining_qty=qty,
            avg_fill_price=0.0,
            prices=[],
            submitted_at=datetime.utcnow(),
            last_update=datetime.utcnow(),
            fill_events=[],
        )
        await self.order_tracker.submit(order)
        result = await self.order_manager.submit_ioc(rest_client, symbol, qty, side)
        if result.get("status") == "success":
            await self.order_tracker.on_event("acked", {"client_order_id": client_order_id})
        return result

    def _get_observations(self) -> dict:
        mid_prices = np.zeros(self.n_assets)
        order_books = {}
        ticks = {}

        for i, sym in enumerate(self.symbols):
            lp = self.shared.live_prices.get(sym)
            if lp:
                mid_prices[i] = lp.mid
            else:
                mid_prices[i] = 100.0 if "BTC" in sym else 10.0

        return {"mid_prices": mid_prices, "order_books": order_books, "ticks": ticks}

    def _features_from_obs(self, obs: dict) -> np.ndarray:
        features = obs.get("features")
        if features is not None and hasattr(features, "obi"):
            return features.obi
        return np.zeros(self.n_assets)

    def _compute_expected_returns(self, features: FeatureVector, regime_probs: np.ndarray, regime: int) -> np.ndarray:
        base_return = 0.001 * np.tanh(features.obi.mean() + features.pressure.mean())
        regime_bonus = np.array([0.002, 0.001, -0.003, -0.002])
        expected_bonus = np.dot(regime_probs, regime_bonus)
        return base_return + expected_bonus + np.zeros(self.n_assets)

    async def run_futures(self):
        self.running = True
        self.shared.loop_start_ts = time.time()
        self.logger.info("Starting futures allocator")

        await self._initialize_futures()

        tasks = [
            asyncio.create_task(self._futures_decision_loop()),
            asyncio.create_task(self._futures_position_monitor()),
            asyncio.create_task(self._idle_loop()),
        ]

        if self.futures_ws and self.listen_key_mgr:
            tasks.append(asyncio.create_task(self._ws_user_loop()))
        if self.futures_market_stream:
            tasks.append(asyncio.create_task(self._ws_market_loop()))

        try:
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            self.logger.info("Futures tasks cancelled")
        finally:
            if self.futures_ws:
                self.futures_ws.running = False
            if self.futures_market_stream:
                self.futures_market_stream.running = False
            await self._futures_emergency_close_all()

    async def _initialize_futures(self):
        fc = self.futures_config
        if not fc:
            self.logger.error("No futures config available")
            return

        futures_rest = BinanceFuturesREST(
            api_key=fc.api_key,
            api_secret=fc.api_secret,
            base_url=fc.rest_url,
        )
        self.futures_rest = futures_rest

        self.leverage_mgr = LeverageManager.create(futures_rest, self.symbols, fc.leverage)
        self.futures_order_mgr = FuturesOrderManager.create(futures_rest)

        skip_exchange = fc.mode == "synthetic" or not fc.api_key
        if not skip_exchange:
            try:
                await self.leverage_mgr.set_all_leverage(self.symbols, fc.leverage)
                self.logger.info(f"Leverage set to {fc.leverage}x for all symbols")

                server_time = await futures_rest.get_server_time()
                self.logger.info(f"Connected to futures: {fc.rest_url}, server_time={server_time}")

                ex_info = await futures_rest.get_exchange_info()
                self.futures_cache["lot_sizes"] = {}
                for s in ex_info.get("symbols", []):
                    sym = s["symbol"]
                    for f in s.get("filters", []):
                        if f.get("filterType") == "LOT_SIZE":
                            self.futures_cache["lot_sizes"][sym] = {
                                "min_qty": float(f.get("minQty", 0)),
                                "max_qty": float(f.get("maxQty", 0)),
                                "step_size": float(f.get("stepSize", 0)),
                            }
                            break
                self.logger.info(f"Loaded LOT_SIZE for {len(self.futures_cache['lot_sizes'])} symbols")

                account = await futures_rest.get_account_info()
                total_wallet = float(account.get("totalWalletBalance", 0))
                self.logger.info(f"Account balance: {total_wallet} USDT")

                positions_raw = await futures_rest.get_positions()
                for p in positions_raw:
                    amt = float(p.get("positionAmt", 0))
                    if abs(amt) > 0:
                        self.futures_positions[p["symbol"]] = p
                        self.logger.info(f"Open position: {p['symbol']} amt={amt}")

                self.margin_state = MarginState(
                    total_balance=total_wallet,
                    total_realized_pnl=0.0,
                    total_unrealized_pnl=0.0,
                    margin_used=0.0,
                    available_balance=total_wallet,
                    margin_ratio=999.0,
                    risk_level=RiskLevel.SAFE,
                )
            except Exception as e:
                self.logger.error(f"Exchange connection failed ({e}), falling back to synthetic mode")
                skip_exchange = True

        if skip_exchange:
            self.logger.info("Synthetic mode: skipping exchange connection")

        # Create WebSocket instances if we have valid exchange connection
        if not skip_exchange and fc.ws_market_url and fc.ws_private_url:
            # Listen key manager manages user data stream
            self.listen_key_mgr = ListenKeyManager(futures_rest)
            try:
                await self.listen_key_mgr.start()
                self.logger.info("ListenKey obtained for user data stream")
            except Exception as e:
                self.logger.error(f"Failed to get listen key: {e}")
                self.listen_key_mgr = None

            if self.listen_key_mgr:
                # User data WebSocket (position, balance, order updates)
                self.futures_ws = BinanceFuturesWebSocket.create(fc.ws_private_url, self.listen_key_mgr)
                self.futures_ws.on_balance_update = self._on_ws_balance_update
                self.futures_ws.on_position_update = self._on_ws_position_update
                self.futures_ws.on_order_update = self._on_ws_order_update
                self.futures_ws.on_connect = self._on_ws_user_connected
                self.futures_ws.on_disconnect = self._on_ws_user_disconnected

            # Market data WebSocket (order books + trades)
            self.futures_market_stream = BinanceFuturesMarketStream(
                ws_market_url=fc.ws_market_url,
                symbols=self.symbols,
            )
            self.futures_market_stream.on_tick = self._on_ws_tick
            self.futures_market_stream.on_book = self._on_ws_book

        self.liquidation_circuit = type("LiquidationCircuit", (), {
            "emergency_stop": False,
            "stop_pnl": fc.emergency_stop_pnl,
            "daily_loss_limit": fc.emergency_stop_pnl,
            "consecutive_api_failures": 0,
            "max_api_failures": 3,
            "daily_pnl": 0.0,
            "daily_pnl_date": datetime.utcnow().strftime("%Y-%m-%d"),
        })()

        self.logger.info("Futures initialization complete")

    async def _futures_decision_loop(self):
        while self.running:
            try:
                await self._futures_make_decision()
                await asyncio.sleep(self.decision_interval)
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error(f"Futures decision loop error: {e}")
                await asyncio.sleep(5)

    async def _futures_make_decision(self):
        fc = self.futures_config
        if not fc or not self.running:
            return

        lc = self.liquidation_circuit
        if lc and lc.emergency_stop:
            self.logger.warning("Circuit breaker active, skipping decision")
            return

        today = datetime.utcnow().strftime("%Y-%m-%d")
        if lc and lc.daily_pnl_date != today:
            lc.daily_pnl = 0.0
            lc.daily_pnl_date = today
            self.daily_pnl = 0.0
            self.daily_pnl_date = today
            lc.emergency_stop = False
            self.logger.info("Daily PnL reset for new day")

        if lc and lc.daily_pnl <= lc.daily_loss_limit:
            if not lc.emergency_stop:
                self.logger.warning(f"Daily loss limit hit ({lc.daily_pnl:.2f}), circuit breaker engaged")
            lc.emergency_stop = True
            return

        # Check availability of real market data vs synthetic
        has_real_data = self._market_stream_connected and any(
            self.order_book_state.get(s) is not None for s in self.symbols
        )

        if has_real_data:
            obs = self._get_observations()
            order_books = {}
            for s in self.symbols:
                if self.futures_market_stream:
                    order_books[s] = await self.futures_market_stream.get_book(s)
            obs["order_books"] = order_books
            obs["ticks"] = dict(self.ticks)
            latent = self.filter_hybrid.get_state()
            features_vec = self.features.extract(
                obs.get("order_books", {}), obs.get("ticks", {}), latent
            )
        else:
            features_vec = self._generate_synthetic_features()

        allow_entry = has_real_data or fc.mode == "synthetic"
        if not allow_entry:
            self.logger.info("Synthetic features + live exchange — skipping entry until real market data arrives")
            self.shared.last_decision_ts = time.time()
            return

        self.shared.current_features = features_vec
        regime_probs, _, stability = self.regime_inference.infer(features_vec.obi)
        regime = int(np.argmax(regime_probs))
        self.shared.current_regime = regime

        edge = self.calibration.calibrate(
            features=features_vec,
            regime=regime,
            regime_stability=stability,
            regime_probs=regime_probs,
            regime_embedding=np.zeros(self.layer_config.manifold_dim),
        )

        expected_returns = self._compute_expected_returns(features_vec, regime_probs, regime)
        prices = {}
        for sym in self.symbols:
            lp = self.shared.live_prices.get(sym)
            prices[sym] = lp.mid if lp else (80000.0 if "BTC" in sym else 3500.0)

        max_loss_remaining = abs(fc.emergency_stop_pnl) - abs(self.daily_pnl) if self.daily_pnl < 0 else abs(fc.emergency_stop_pnl)

        if has_real_data:
            try:
                account = await self.futures_rest.get_account_info()
                total_wallet = float(account.get("totalWalletBalance", 0))
                total_unrealized = float(account.get("totalUnrealizedProfit", 0))
                positions_raw = account.get("positions", [])
                for p in positions_raw:
                    amt = float(p.get("positionAmt", 0))
                    if abs(amt) > 0:
                        self.futures_positions[p["symbol"]] = p
                    elif p["symbol"] in self.futures_positions:
                        del self.futures_positions[p["symbol"]]
                margin_used = sum(
                    abs(float(p.get("positionAmt", 0))) * float(p.get("markPrice", 0)) / fc.leverage
                    for p in positions_raw
                )
                available = total_wallet - margin_used
                margin_level = (total_wallet / margin_used) if margin_used > 0 else 999.0
                if margin_level < 1.5:
                    risk = RiskLevel.LIQUIDATION
                elif margin_level < 2.0:
                    risk = RiskLevel.DANGER
                elif margin_level < 3.0:
                    risk = RiskLevel.CAUTION
                else:
                    risk = RiskLevel.SAFE
                self.margin_state = MarginState(
                    total_balance=total_wallet,
                    total_realized_pnl=0.0,
                    total_unrealized_pnl=total_unrealized,
                    margin_used=margin_used,
                    available_balance=available,
                    margin_ratio=margin_level,
                    risk_level=risk,
                )
                self.futures_api_failures = 0
            except Exception as e:
                self.futures_api_failures += 1
                self.logger.error(f"Futures API error ({self.futures_api_failures}): {e}")
                if self.futures_api_failures >= 3:
                    self.logger.critical("3 consecutive API failures — emergency stop")
                    self.liquidation_circuit.emergency_stop = True
                    await self._futures_emergency_close_all()
                    return

        decisions = self.optimizer.optimize_futures(
            regime_probs=regime_probs,
            expected_returns=expected_returns,
            current_positions=self.futures_positions,
            margin_state=self.margin_state,
            max_loss_remaining=max_loss_remaining,
            regime=regime,
            regime_stability=stability,
            prices=prices,
            futures_config=fc,
        )

        for sym, qty, direction in decisions:
            side = "BUY" if direction == "LONG" else "SELL"
            if self.futures_order_mgr:
                try:
                    ls = self.futures_cache.get("lot_sizes", {}).get(sym, {})
                    if ls:
                        step = ls.get("step_size", 0)
                        if step > 0:
                            # Round UP to ensure notional stays above minimum
                            qty = -(-qty // step) * step  # ceil division
                            qty = max(qty, ls.get("min_qty", 0))
                    # Ensure notional meets minimum
                    min_notional = lc.stop_pnl if lc else self.futures_config.min_notional if self.futures_config else 50.0
                    while qty * prices.get(sym, 0) < min_notional:
                        qty += ls.get("step_size", 0.001) if ls else 0.001
                    order = await self.futures_order_mgr.submit_market(sym, side, qty)
                    msg = f"Futures entry: {direction} {qty} {sym} -> {order.status}"
                    if order.error:
                        msg += f" ({order.error})"
                    self.logger.info(msg)

                    if order.status == FuturesOrderStatus.FILLED:
                        entry_price = order.avg_fill_price if order.avg_fill_price else prices.get(sym, 0)
                        if direction == "LONG":
                            stop_price = entry_price * 0.90
                            tp_price = entry_price * 1.20
                        else:
                            stop_price = entry_price * 1.10
                            tp_price = entry_price * 0.80

                        stop_side = "SELL" if direction == "LONG" else "BUY"
                        tp_side = "SELL" if direction == "LONG" else "BUY"
                        await self.futures_order_mgr.submit_stop(sym, stop_side, qty, stop_price)
                        await self.futures_order_mgr.submit_take_profit(sym, tp_side, qty, tp_price)
                        self.logger.info(f"SL={stop_price:.2f} TP={tp_price:.2f} for {sym}")
                except Exception as e:
                    self.logger.error(f"Futures entry failed for {sym}: {e}")

        self.shared.last_decision_ts = time.time()

    async def _futures_position_monitor(self):
        while self.running:
            try:
                fc = self.futures_config
                if not fc or fc.mode == "synthetic" or not self.futures_rest:
                    await asyncio.sleep(30)
                    continue

                if self.liquidation_circuit and self.liquidation_circuit.emergency_stop:
                    await self._futures_emergency_close_all()
                    await asyncio.sleep(60)
                    continue

                try:
                    positions_raw = await self.futures_rest.get_positions()
                except Exception as e:
                    self.futures_api_failures += 1
                    self.logger.warning(f"Position monitor API error: {e}")
                    await asyncio.sleep(5)
                    continue

                open_positions = [p for p in positions_raw if abs(float(p.get("positionAmt", 0))) > 0]
                total_realized = 0.0

                for p in open_positions:
                    sym = p["symbol"]
                    amt = float(p.get("positionAmt", 0))
                    upnl = float(p.get("unrealizedProfit", 0))
                    entry = float(p.get("entryPrice", 0))
                    mark = float(p.get("markPrice", 0))
                    pnl_pct = ((mark - entry) / entry) * 100 if entry > 0 else 0

                    was_tracked = sym in self.futures_positions
                    self.futures_positions[sym] = p

                    if not was_tracked and self.futures_order_mgr and sym not in self._futures_sltp_placed:
                        direction = "LONG" if amt > 0 else "SHORT"
                        qty = abs(amt)
                        sl_pct = fc.stop_loss_dollar / (qty * entry) if qty * entry > 0 else 0.04
                        tp_pct = fc.take_profit_dollar / (qty * entry) if qty * entry > 0 else 0.08
                        if direction == "LONG":
                            sl_price = entry * (1 - sl_pct)
                            tp_price = entry * (1 + tp_pct)
                            sl_side = "SELL"
                            tp_side = "SELL"
                        else:
                            sl_price = entry * (1 + sl_pct)
                            tp_price = entry * (1 - tp_pct)
                            sl_side = "BUY"
                            tp_side = "BUY"
                        try:
                            await self.futures_order_mgr.submit_stop(sym, sl_side, qty, sl_price, reduce_only=True)
                            await self.futures_order_mgr.submit_take_profit(sym, tp_side, qty, tp_price, reduce_only=True)
                            self._futures_sltp_placed.add(sym)
                            self.logger.info(f"SL={sl_price:.2f} TP={tp_price:.2f} placed for {sym} {direction}")
                        except Exception as e:
                            self.logger.error(f"Failed to place SL/TP for {sym}: {e}")

                    self.logger.info(f"Position {sym}: amt={amt}, uPnL={upnl:.2f}, entry={entry:.2f}, mark={mark:.2f}, pnl%={pnl_pct:.2f}%")

                    realized_str = p.get("realizedPnl", "0")
                    try:
                        total_realized += float(realized_str)
                    except (ValueError, TypeError):
                        pass

                closed_symbols = [sym for sym in list(self.futures_positions.keys())
                                   if sym not in {p["symbol"] for p in open_positions}]
                for sym in closed_symbols:
                    old_pos = self.futures_positions.pop(sym, None)
                    self._futures_sltp_placed.discard(sym)
                    if old_pos:
                        # Track trade performance when position closes
                        await self._track_trade_performance(sym, old_pos)

                trades_this_cycle = 0
                realized_change = total_realized - getattr(self, "_last_realized_pnl", 0)
                if abs(realized_change) > 0.01:
                    trades_this_cycle = 1
                    if self.daily_pnl_date == datetime.utcnow().strftime("%Y-%m-%d"):
                        self.daily_pnl += realized_change
                        if self.liquidation_circuit:
                            self.liquidation_circuit.daily_pnl += realized_change
                    self.logger.info(f"Realized PnL change: {realized_change:.2f}, daily total: {self.daily_pnl:.2f}")
                self._last_realized_pnl = total_realized

                if self.daily_pnl <= fc.emergency_stop_pnl if fc else -20:
                    self.logger.warning(f"Daily loss limit reached: {self.daily_pnl:.2f}")
                    if self.liquidation_circuit:
                        self.liquidation_circuit.emergency_stop = True
                    await self._futures_emergency_close_all()
                    await asyncio.sleep(60)
                elif trades_this_cycle >= fc.max_positions if fc else 2:
                    self.logger.info("Max trades reached for this cycle")
                await asyncio.sleep(self.execution_poll_interval)
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error(f"Position monitor error: {e}")
                await asyncio.sleep(5)

    async def _futures_emergency_close_all(self):
        self.logger.warning("EMERGENCY: Closing all futures positions")
        if not self.futures_rest or not self.futures_order_mgr:
            self.logger.warning("No futures client to close positions with")
            return

        try:
            positions_raw = await self.futures_rest.get_positions()
        except Exception as e:
            self.logger.error(f"Could not fetch positions for emergency close: {e}")
            return

        for p in positions_raw:
            sym = p.get("symbol", "")
            amt = float(p.get("positionAmt", 0))
            if abs(amt) <= 0:
                continue
            side = "LONG" if amt > 0 else "SHORT"
            self.logger.warning(f"Emergency closing {side} {amt} {sym}")
            try:
                await self.futures_order_mgr.cancel_all(sym)
                await self.futures_order_mgr.close_position(sym, side, amt)
                self.logger.info(f"Emergency close ok: {sym}")
            except Exception as e:
                self.logger.error(f"Emergency close failed for {sym}: {e}")

        self.futures_positions.clear()
        self.logger.warning("Emergency close complete")

    async def _futures_emergency_close_all(self):
        self.logger.warning("EMERGENCY: Closing all futures positions")
        if not self.futures_rest or not self.futures_order_mgr:
            self.logger.warning("No futures client to close positions with")
            return

        try:
            positions_raw = await self.futures_rest.get_positions()
        except Exception as e:
            self.logger.error(f"Could not fetch positions for emergency close: {e}")
            return

        for p in positions_raw:
            sym = p.get("symbol", "")
            amt = float(p.get("positionAmt", 0))
            if abs(amt) <= 0:
                continue
            side = "LONG" if amt > 0 else "SHORT"
            self.logger.warning(f"Emergency closing {side} {amt} {sym}")
            try:
                await self.futures_order_mgr.cancel_all(sym)
                await self.futures_order_mgr.close_position(sym, side, amt)
                self.logger.info(f"Emergency close ok: {sym}")
            except Exception as e:
                self.logger.error(f"Emergency close failed for {sym}: {e}")

        self.futures_positions.clear()
        self.logger.warning("EMERGENCY: Closing complete")

    def _generate_synthetic_features(self) -> FeatureVector:
        rng = self._futures_rng
        regime = rng.integers(0, 4)
        if regime == 0:
            obi_base = rng.uniform(0.3, 0.7)
            pressure_base = rng.uniform(-0.02, 0.02)
        elif regime == 1:
            obi_base = rng.uniform(0.6, 0.9)
            pressure_base = rng.uniform(0.02, 0.08)
        elif regime == 2:
            obi_base = rng.uniform(0.1, 0.4)
            pressure_base = rng.uniform(-0.08, -0.02)
        else:
            obi_base = rng.uniform(0.2, 0.8)
            pressure_base = rng.uniform(-0.05, 0.05)

        n = self.n_assets
        obi_vec = np.array([obi_base + rng.uniform(-0.1, 0.1) for _ in range(n)])
        pressure_vec = np.array([pressure_base + rng.uniform(-0.01, 0.01) for _ in range(n)])

        return FeatureVector(
            timestamp=datetime.utcnow(),
            obi=obi_vec,
            spread_vol=np.array([rng.uniform(0.001, 0.01) for _ in range(n)]),
            intensity=np.array([rng.uniform(0, 10) for _ in range(n)]),
            depth_decay=np.array([rng.uniform(0.1, 0.9) for _ in range(n)]),
            pressure=pressure_vec,
            vol_adjusted_spread=np.array([rng.uniform(0.001, 0.005) for _ in range(n)]),
            queue_urgency=np.array([rng.uniform(-0.5, 0.5) for _ in range(n)]),
        )

    async def _track_trade_performance(self, symbol: str, position_data: dict):
        """Track performance of a closed position and update metrics."""
        try:
            # Extract position data
            position_amt = float(position_data.get("positionAmt", 0))
            if abs(position_amt) <= 0:
                return
                
            entry_price = float(position_data.get("entryPrice", 0))
            exit_price = float(position_data.get("markPrice", 0))  # Use current mark price as exit
            
            # Determine position side
            side = "LONG" if position_amt > 0 else "SHORT"
            quantity = abs(position_amt)
            
            # Calculate P&L: LONG = quantity × (exit - entry), SHORT = quantity × (entry - exit)
            if side == "LONG":
                pnl = quantity * (exit_price - entry_price)
            else:  # SHORT
                pnl = quantity * (entry_price - exit_price)
            
            # Determine exit reason based on how position closed
            # For now, we'll use MANUAL_CLOSE as default since we don't have SL/TP tracking here
            # In a more complete implementation, we'd check if it hit SL/TP levels
            exit_reason = TradeExitReason.MANUAL_CLOSE
            
            # Create trade record
            trade_record = TradeRecord(
                symbol=symbol,
                side=OrderSide.BUY if side == "LONG" else OrderSide.SELL,
                quantity=quantity,
                entry_price=entry_price,
                exit_price=exit_price,
                entry_time=datetime.utcnow(),  # We don't have entry time stored, use now as approximation
                exit_time=datetime.utcnow(),
                pnl=pnl,
                exit_reason=exit_reason,
                confidence=0.8,  # Moderate confidence in exit reason classification
                regime_at_entry=self.shared.current_regime if self.shared.current_features else 0,
                regime_at_exit=self.shared.current_regime if self.shared.current_features else 0,
                holding_period_seconds=0.0,  # We don't track entry time accurately yet
                is_synthetic=getattr(self, 'synthetic_phase_on', True)
            )
            
            # Add to position history
            async with self._position_lock:
                self.position_history.append(trade_record)
                
                # Keep only last 1000 trades to prevent memory issues
                if len(self.position_history) > 1000:
                    self.position_history = self.position_history[-1000:]
            
            # Update performance metrics
            self._update_performance_metrics(pnl)
            
            self.logger.info(
                f"Trade tracked: {symbol} {side} {quantity:.6f} @ {entry_price:.2f} -> {exit_price:.2f}, P&L: {pnl:.2f} USDT"
            )
            
        except Exception as e:
            self.logger.error(f"Error tracking trade performance for {symbol}: {e}")
            import traceback
            self.logger.error(traceback.format_exc())

    def _update_performance_metrics(self, pnl: float):
        """Update performance metrics with a new trade P&L."""
        metrics = self.performance_metrics
        
        # Update basic counts
        metrics.total_trades += 1
        if pnl > 0:
            metrics.winning_trades += 1
            metrics.gross_profit += pnl
            if pnl > metrics.largest_win:
                metrics.largest_win = pnl
        else:
            metrics.losing_trades += 1
            metrics.gross_loss += abs(pnl)  # Store as positive number
            if abs(pnl) > metrics.largest_loss:
                metrics.largest_loss = abs(pnl)
        
        # Calculate derived metrics
        metrics.net_profit = metrics.gross_profit - metrics.gross_loss
        metrics.profit_factor = (
            metrics.gross_profit / metrics.gross_loss 
            if metrics.gross_loss > 0 else 0.0
        )
        metrics.win_rate = (
            (metrics.winning_trades / metrics.total_trades) * 100
            if metrics.total_trades > 0 else 0.0
        )
        metrics.expectancy = (
            (metrics.win_rate / 100.0 * metrics.avg_win) + 
            ((1 - metrics.win_rate / 100.0) * -metrics.avg_loss)
            if metrics.total_trades > 0 else 0.0
        )
        
        # Update averages
        if metrics.winning_trades > 0:
            metrics.avg_win = metrics.gross_profit / metrics.winning_trades
        if metrics.losing_trades > 0:
            metrics.avg_loss = metrics.gross_loss / metrics.losing_trades
            
        # Update streaks
        if pnl > 0:
            if metrics.current_streak >= 0:
                metrics.current_streak += 1
            else:
                metrics.current_streak = 1
        else:
            if metrics.current_streak <= 0:
                metrics.current_streak -= 1
            else:
                metrics.current_streak = -1
                
        metrics.max_streak = max(metrics.max_streak, abs(metrics.current_streak))
        
        # Update confidence interval for win rate
        if metrics.total_trades > 0:
            ci_lower, ci_upper = calculate_confidence_interval(
                metrics.winning_trades, metrics.total_trades
            )
            metrics.confidence_interval_lower = ci_lower
            metrics.confidence_interval_upper = ci_upper
            metrics.sample_size_adequate = is_sample_size_adequate(metrics.total_trades)
            
        metrics.last_updated = datetime.utcnow()

    async def _on_ws_user_connected(self):
        self._user_stream_connected = True
        self.logger.info("User data WebSocket connected")

    async def _on_ws_user_disconnected(self):
        self._user_stream_connected = False
        self.logger.warning("User data WebSocket disconnected")

    async def _on_ws_market_connected(self):
        self._market_stream_connected = True
        self.logger.info("Market data WebSocket connected — switching to live features")

    async def _on_ws_market_disconnected(self):
        self._market_stream_connected = False
        self.logger.warning("Market data WebSocket disconnected — switching to synthetic features")

    async def _on_ws_balance_update(self, data: dict):
        if not self.margin_state:
            return
        self.margin_state.total_balance = float(data.get("wallet_balance", self.margin_state.total_balance))
        self.logger.info(f"Balance update: wallet={self.margin_state.total_balance:.2f}")

    async def _on_ws_position_update(self, data: dict):
        sym = data.get("symbol")
        amt = float(data.get("position_amt", 0))
        if sym:
            if abs(amt) > 0:
                self.futures_positions[sym] = {
                    "symbol": sym,
                    "positionAmt": str(amt),
                    "entryPrice": str(data.get("entry_price", 0)),
                    "markPrice": str(data.get("mark_price", 0)),
                    "unrealizedProfit": str(data.get("unrealized_pnl", 0)),
                }
                is_new = sym not in self._futures_sltp_placed
                if is_new and self.futures_order_mgr:
                    direction = "LONG" if amt > 0 else "SHORT"
                    qty = abs(amt)
                    entry = float(data.get("entry_price", 0))
                    if entry <= 0:
                        return
                    sl_pct = self.futures_config.stop_loss_dollar / (qty * entry) if qty * entry > 0 else 0.04
                    tp_pct = self.futures_config.take_profit_dollar / (qty * entry) if qty * entry > 0 else 0.08
                    if direction == "LONG":
                        sl_price = entry * (1 - sl_pct)
                        tp_price = entry * (1 + tp_pct)
                        sl_side = tp_side = "SELL"
                    else:
                        sl_price = entry * (1 + sl_pct)
                        tp_price = entry * (1 - tp_pct)
                        sl_side = tp_side = "BUY"
                    try:
                        await self.futures_order_mgr.submit_stop(sym, sl_side, qty, sl_price, reduce_only=True)
                        await self.futures_order_mgr.submit_take_profit(sym, tp_side, qty, tp_price, reduce_only=True)
                        self._futures_sltp_placed.add(sym)
                        self.logger.info(f"WS SL={sl_price:.2f} TP={tp_price:.2f} for {sym} {direction}")
                    except Exception as e:
                        self.logger.error(f"WS SL/TP failed for {sym}: {e}")
            else:
                self.futures_positions.pop(sym, None)
                self._futures_sltp_placed.discard(sym)
                self.logger.info(f"Position closed via WS: {sym}")

    async def _on_ws_order_update(self, data: dict):
        oid = data.get("i", "")
        sym = data.get("s", "")
        side = data.get("S", "")
        status = data.get("X", "")
        filled = float(data.get("z", 0))
        cum_quote = float(data.get("Z", 0))
        if status == "FILLED" and filled > 0:
            self.logger.info(f"Order filled via WS: {sym} {side} {filled} qty, realized={cum_quote:.2f}")

    async def _on_ws_tick(self, tick: MarketTick):
        self.ticks[tick.symbol] = tick
        self.shared.live_prices[tick.symbol] = LivePrice(
            bid=tick.bid if tick.bid else tick.mid_price,
            ask=tick.ask if tick.ask else tick.mid_price,
            mid=tick.mid_price,
            timestamp=tick.timestamp,
        )

    async def _on_ws_book(self, sym: str, snapshot: any):
        self.order_book_state[sym] = snapshot

    async def _ws_user_loop(self):
        if not self.futures_ws:
            return
        self.futures_ws.on_connect = self._on_ws_user_connected
        self.futures_ws.on_disconnect = self._on_ws_user_disconnected
        await self.futures_ws.connect()

    async def _ws_market_loop(self):
        if not self.futures_market_stream:
            return
        self.futures_market_stream.on_tick = self._on_ws_tick
        self.futures_market_stream.on_book = self._on_ws_book
        self.futures_market_stream.on_connect = self._on_ws_market_connected
        self.futures_market_stream.on_disconnect = self._on_ws_market_disconnected
        await self.futures_market_stream.connect()
