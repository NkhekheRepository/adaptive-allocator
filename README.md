# Adaptive Allocator — POMDP-Based Autonomous Capital Allocation System

A production-grade closed-loop stochastic control system for adaptive capital allocation in non-stationary crypto markets.

> **NOT a trading bot. NOT a prediction engine. A POMDP-based stochastic control system operating under uncertainty with online adaptive learning.**

---

## What It Does

```
Market Data (L1) → State Estimation (L2) → Features (L3) → Regime Inference (L4)
  → Calibration (L5) → Optimization (L6) → Execution (L7) → Feedback (L8)
  → Learning (L9) → [loop]
```

- **L1**: Binance WebSocket streaming (order books, trades, tick-by-tick)
- **L2**: Rao-Blackwellized Particle Filter (RBPF) — Kalman for price/velocity, PF for regime
- **L3**: Microstructure features (OBI, depth decay, spread vol, trade intensity)
- **L4**: 4-state Gaussian HMM + continuous regime manifold + changepoint detection
- **L5**: Isotonic/Platt calibration of edge probability + uncertainty decomposition
- **L6**: CVXPY constrained optimization (leverage, drawdown, VaR, liquidity)
- **L7**: Stochastic execution (fill model, slippage, dampening mechanisms)
- **L8**: Closed-loop belief updates with decay + market impact injection
- **L9**: ADWIN + embedding drift detection + retrain triggers
- **L10**: Async concurrent orchestration (decision loop + execution loop)

---

## Architecture Highlights

| Feature | Implementation |
|---|---|
| **State estimation** | RBPF: Kalman (price/velocity, analytic) + Particle filter (regime, 4D) |
| **Regime inference** | Gaussian HMM + PCA manifold + CUSUM changepoint |
| **Calibration** | Isotonic regression + Brier score monitoring |
| **Optimization** | CVXPY + Ledoit-Wolf covariance (regime-conditioned) |
| **Execution** | IOC orders, sigmoid fill model, dampening (cooldown + impact + decay + hysteresis) |
| **Feedback loop** | Belief decay (α=0.85) + market impact injection into Kalman |
| **Drift detection** | ADWIN + embedding shift + Brier degradation |
| **Concurrency** | Async decision loop (60s) + execution loop (2s) with shared state |
| **Order lifecycle** | State machine: PENDING → OPEN → PARTIAL → FILLED |
| **Bootstrap** | Synthetic → Transitioning → Real (hard reset at N=100 trades) |

---

## Quick Start

### Prerequisites

- **Python 3.12+**
- **Binance account** (for live trading) or run in synthetic mode

### Step 1 — Install Dependencies

```bash
cd /home/tapi/adaptive_allocator
bash scripts/install_deps.sh
```

This installs: numpy, scipy, cvxpy, pydantic, websockets, aiohttp, pandas, pyarrow, statsmodels, scikit-learn, fastapi, uvicorn, pytest, ruff, hmmlearn.

> **Note**: `hmmlearn` sometimes requires `libgfortran5`. On Ubuntu: `sudo apt install gfortran`. On macOS: `brew install gcc`.

### Step 2 — Run in Synthetic Mode (No API keys needed)

```bash
bash scripts/run_testnet.sh
```

Runs with synthetic market data generation. No Binance connection required.

### Step 3 — Run with Binance Testnet

Edit `config/exchanges.toml` with your testnet API keys:

```toml
[futures.testnet]
api_key = "YOUR_API_KEY"
api_secret = "YOUR_SECRET"
```

Then run:

```bash
python3 -m adaptive_allocator futures --mode testnet --api --port 8000
```

### Step 4 — Access the API

Open: **http://localhost:8000/docs** for interactive API documentation.

---

## Supported Symbols

9 active trading pairs across 3 tiers:

| Tier | Symbols | Description |
|------|---------|-------------|
| **1** | BTCUSDT, ETHUSDT | High market cap, lowest risk |
| **2** | BNBUSDT, SOLUSDT, XRPUSDT, ADAUSDT | Medium market cap |
| **3** | DOGEUSDT, AVAXUSDT, DOTUSDT | Higher volatility |

---

## CLI Commands

### Futures Mode (USDT-M Futures with SL/TP, Leverage, Margin)

```bash
# Full futures mode with all 9 symbols
python3 -m adaptive_allocator futures --mode testnet --api --port 8000

# Custom symbols
python3 -m adaptive_allocator futures --mode testnet --symbols BTCUSDT ETHUSDT SOLUSDT --api

# With verbose logging
python3 -m adaptive_allocator futures --mode testnet --api --verbose
```

### Spot Mode

```bash
# Spot trading mode
python3 -m adaptive_allocator run --mode testnet --api --port 8000

# Mainnet (requires API keys)
python3 -m adaptive_allocator run --mode mainnet

# Synthetic bootstrap mode
python3 -m adaptive_allocator run --mode synthetic
```

### Other Commands

```bash
# Replay historical data
python3 -m adaptive_allocator replay --data logs/ticks.parquet

# Trigger manual retraining
python3 -m adaptive_allocator retrain

# Run via script
bash scripts/run_futures.sh
```

---

## Futures Mode

Unlike spot trading, futures mode provides:

- **Leverage**: Trade with 1x-125x leverage (configured per symbol)
- **Stop Loss / Take Profit**: Auto-placed SL/TP on position entry
- **Margin Management**: Real-time margin ratio monitoring
- **Position Tracking**: Live P&L calculation per position
- **Emergency Close**: Automatic position liquidation on daily loss limit

### Risk Configuration

Edit `config/exchanges.toml` under `[futures.risk]`:

```toml
[futures.risk]
leverage = 20              # 1-125x per symbol
max_position_notional = 50.0   # Max $ per position
max_portfolio_notional = 500.0 # Total portfolio cap
stop_loss_dollar = 2.0         # SL in USDT
take_profit_dollar = 4.0      # TP in USDT
min_notional = 50.0            # Min order size
max_positions = 10             # Concurrent positions limit
emergency_stop_pnl = -30.0     # Daily loss limit (USDT)
liquidation_buffer = 0.50      # Margin buffer before liquidation
```

### Position Lifecycle

1. **Entry**: Market order placed with calculated quantity
2. **SL/TP Placement**: Stop loss and take profit orders placed immediately
3. **Monitoring**: Position monitored every 2 seconds via WebSocket
4. **Exit**: Either SL/TP hit, manual close, or emergency liquidation

---

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | System health check |
| `/status` | GET | System status, symbols, bootstrap phase, trade counts |
| `/allocations` | GET | Current portfolio weights per asset |
| `/regime` | GET | Regime probabilities (4 states) + stability score |
| `/metrics` | GET | Layer latency metrics + calibration scores |
| `/performance/summary` | GET | Aggregated trade metrics (win rate, profit factor, expectancy) |
| `/performance/trades` | GET | Recent closed trades (with `?limit=N`) |
| `/performance/by-symbol` | GET | Per-symbol performance breakdown |
| `/performance/by-regime` | GET | Per-regime performance breakdown |
| `/trigger-retrain` | POST | Force model retraining |
| `/checkpoint` | POST | Force state snapshot |
| `/ws/live` | WS | Live allocation stream (WebSocket) |

---

## Configuration

All settings are in `config/*.toml`:

```bash
config/risk.toml              # Risk parameters
config/exchanges.toml         # Binance API + futures config
config/symbols.toml          # Asset list + tiers
config/layers.toml           # Per-layer hyperparameters
```

To switch to **conservative** mode, edit `config/risk.toml`:

```toml
[profile]
name = "conservative"

[profile.leverage]
max_leverage = 1.0          # was 2.0

[profile.risk]
max_drawdown = 0.10          # was 0.20
risk_aversion = 3.0          # was 1.5

[profile.bootstrap]
max_exposure_synthetic = 0.01   # was 0.05
max_exposure_real = 0.10         # was 0.20
```

---

## Running Tests

```bash
cd /home/tapi/adaptive_allocator
python3 -m pytest tests/test_system.py -v --tb=short
```

Quick test summary:

```bash
python3 -m pytest tests/test_system.py -v --tb=short 2>&1 | tail -20
```

---

## Project Structure

```
adaptive_allocator/
├── pyproject.toml              # Package + dependencies
├── .gitignore                   # Excludes: logs, __pycache__, config/exchanges.toml
├── config/
│   ├── risk.toml               # Risk parameters
│   ├── exchanges.toml          # Binance API + futures config
│   ├── symbols.toml           # Asset list + tiers
│   └── layers.toml            # Per-layer hyperparameters
├── src/adaptive_allocator/
│   ├── __main__.py             # Entry point
│   ├── cli.py                  # CLI commands
│   ├── config.py               # TOML config loader
│   ├── layers/
│   │   ├── l1_ingestion/       # WebSocket + REST + order book
│   │   ├── l2_state_estimation/ # Kalman + RBPF + Hybrid + Vol
│   │   ├── l3_microstructure/   # Feature engine
│   │   ├── l4_regime/          # HMM + Manifold + Changepoint
│   │   ├── l5_calibration/     # Calibration + Brier tracker
│   │   ├── l6_optimization/     # CVXPY optimizer + covariance
│   │   ├── l7_execution/       # Dampening + execution + impact
│   │   ├── l8_feedback/        # Belief updater + impact
│   │   └── l9_learning/        # Drift detection + retrain
│   ├── core/
│   │   ├── types.py            # Pydantic models
│   │   └── loop_controller.py  # Async orchestration
│   ├── infrastructure/
│   │   ├── observability.py     # Logging + metrics
│   │   └── api_server.py       # FastAPI REST
│   └── persistence/            # State persistence
├── tests/
│   └── test_system.py          # Test suite
├── scripts/
│   ├── install_deps.sh         # Dependency installer
│   ├── run_testnet.sh         # Quick launcher (spot mode)
│   ├── run_futures.sh         # Futures mode launcher
│   └── run_paper_trade.sh     # Paper trade mode
├── docs/
│   ├── FUTURES_MODE.md        # Futures-specific guide
│   └── API_REFERENCE.md        # Complete API documentation
└── README.md
```

---

## Bootstrap Protocol

The system starts with **no historical data**. It follows a 3-phase bootstrap:

| Phase | Trigger | Max Exposure | Calibration |
|---|---|---|---|
| **Synthetic** | Cold start | 5% per asset | Synthetic trades (N=1000) |
| **Transitioning** | ≥50 real trades | 10% per asset | Mix synthetic + real |
| **Real** | ≥100 real trades | 20% per asset | Real trades only |

The system will log a warning while in synthetic mode:
```
WARNING: Running on synthetic calibration. Results not yet representative.
```

---

## Key Files

| File | Purpose |
|---|---|
| `layers/l2_state_estimation/kalman_filter.py` | RBPF: Kalman + particle filter |
| `layers/l4_regime/hmm_regime.py` | 4-state HMM + manifold + changepoint |
| `layers/l5_calibration/calibration_engine.py` | Isotonic calibration + Brier score |
| `layers/l6_optimization/constrained_optimizer.py` | CVXPY solver + Ledoit-Wolf |
| `layers/l7_execution/execution_engine.py` | Dampening + execution model |
| `layers/l9_learning/drift_detector.py` | ADWIN + embedding + retrain triggers |
| `core/loop_controller.py` | Async decision + execution loops |
| `infrastructure/api_server.py` | FastAPI REST + WebSocket |

---

## Troubleshooting

**`hmmlearn` won't install:**
```bash
sudo apt install gfortran libopenblas-dev
pip install hmmlearn
```
The regime inference will fall back to uniform prior without it — the system still works.

**CVXPY solve fails on covariance:**
The `CovarianceModel` uses Ledoit-Wolf shrinkage + PSD projection. If it still fails, reduce `window` in `layers.toml` under `[l6_optimization.covariance]`.

**WebSocket won't connect:**
Binance testnet WebSocket URL may change. Check the current testnet URL and update `config/exchanges.toml`.

**No orders being placed:**
The dampening engine requires no recent trades on an asset. Check `cooldown_seconds` in `config/risk.toml`.

**Futures mode: "Synthetic features + live exchange — skipping entry":**
The system is waiting for real market data from WebSocket. Ensure:
- Market data WebSocket is connected (`ws_market_url` in config)
- Order books are being received for configured symbols
- Network connectivity to `wss://stream.binancefuture.com`

**Position not appearing on Binance:**
- Check API keys are correct in `config/exchanges.toml`
- Verify account has sufficient margin
- Check leverage settings match exchange minimums

---

## Security Notes

- **Never commit** `config/exchanges.toml` to version control (contains API keys)
- **Always use** `.gitignore` to exclude sensitive files
- **Testnet recommended** for initial testing
- **Start small**: Use conservative risk parameters before scaling up

---


## Recent Changes (as of 2026-05-12)

- Fixed peak equity initialization: now uses actual balance (total_balance + total_unrealized_pnl) instead of hardcoded value, preventing false drawdown triggers.
- Enhanced G6 gate: detects direction conflicts between existing positions and new signals (e.g., existing SHORT vs new LONG).
- Implemented conflict resolution: closes conflicting positions (using reduce_only market orders) before executing new signals, sorted by signal strength.
- Drawdown threshold set to 5% (configurable via max_drawdown_pct in exchanges.toml).
- Added 12-hour cooldown after emergency stop (configurable via cooldown_hours).
- Implemented Kelly-fraction vol-adjusted position sizing (replaces static $50 notional).
- Added operational metrics API endpoints: GET /positions, GET /margin, GET /signals, GET /gates.
- Changed market stream to depth20@100ms for real 20-level order book features (OBI, spread, depth decay).
- Added 14 decision cycle diagnostic checkpoints for observability.
- Reduced position logging frequency from ~270/min to ~9/min via execution_poll_seconds=30 in layers.toml.
- Wrapped performance metrics and trade tracking in try/except guards to prevent crashes on missing data.

## License

MIT