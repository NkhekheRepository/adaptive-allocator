# API Reference

Complete REST API documentation for the Adaptive Allocator system.

## Base URL

```
http://localhost:8000
```

When running with `--port 8000` (default).

Interactive documentation: **http://localhost:8000/docs** (Swagger UI)

---

## Health

### `GET /health`

System health check.

**Response:**
```json
{
  "status": "healthy",
  "timestamp": "2026-05-11T15:30:00.000000"
}
```

**Curl Example:**
```bash
curl http://localhost:8000/health
```

---

## Status

### `GET /status`

Get current system status.

**Response:**
```json
{
  "status": "running",
  "symbols": ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT", "DOGEUSDT", "AVAXUSDT", "DOTUSDT"],
  "bootstrap_phase": "synthetic",
  "real_trades": 0,
  "synthetic_trades": 0,
  "uptime_seconds": 3600.5
}
```

**Fields:**
| Field | Type | Description |
|-------|------|-------------|
| `status` | string | `running` or `stopped` |
| `symbols` | array | List of configured trading symbols |
| `bootstrap_phase` | string | `synthetic`, `transitioning`, or `real` |
| `real_trades` | int | Number of real (non-synthetic) trades |
| `synthetic_trades` | int | Number of synthetic trades |
| `uptime_seconds` | float | Seconds since system start |

**Curl Example:**
```bash
curl http://localhost:8000/status
```

---

## Allocations

### `GET /allocations`

Get current portfolio allocations.

**Response:**
```json
{
  "allocations": {
    "BTCUSDT": 0.15,
    "ETHUSDT": 0.12,
    "BNBUSDT": 0.08,
    "SOLUSDT": 0.10,
    "XRPUSDT": 0.05,
    "ADAUSDT": 0.07,
    "DOGEUSDT": 0.08,
    "AVAXUSDT": 0.10,
    "DOTUSDT": 0.25
  },
  "confidence": 0.75,
  "regime": 0,
  "expected_return": 0.0015,
  "expected_risk": 0.02,
  "timestamp": "2026-05-11T15:30:00.000000"
}
```

**Fields:**
| Field | Type | Description |
|-------|------|-------------|
| `allocations` | object | Symbol to weight mapping |
| `confidence` | float | Allocation confidence (0-1) |
| `regime` | int | Current regime (0-3) |
| `expected_return` | float | Expected return estimate |
| `expected_risk` | float | Expected risk estimate |
| `timestamp` | string | Timestamp of allocation |

---

## Regime

### `GET /regime`

Get current market regime inference.

**Response:**
```json
{
  "regime_probs": [0.65, 0.20, 0.10, 0.05],
  "dominant_regime": 0,
  "stability": 0.82,
  "regime_names": ["TRENDING", "MEAN_REVERSION", "VOLATILITY_SHOCK", "LIQUIDITY_STRESS"]
}
```

**Regime Definitions:**
| ID | Name | Description |
|----|------|-------------|
| 0 | TRENDING | Strong directional movement |
| 1 | MEAN_REVERSION | Price oscillating around mean |
| 2 | VOLATILITY_SHOCK | High volatility event |
| 3 | LIQUIDITY_STRESS | Low liquidity conditions |

**Fields:**
| Field | Type | Description |
|-------|------|-------------|
| `regime_probs` | array | Probability distribution over 4 regimes |
| `dominant_regime` | int | Most likely regime (0-3) |
| `stability` | float | Regime stability score (0-1) |
| `regime_names` | array | Names corresponding to regime IDs |

---

## Metrics

### `GET /metrics`

Get layer latency metrics and calibration scores.

**Response:**
```json
{
  "l1_ingestion_latency_ms": 5.2,
  "l2_state_latency_ms": 12.3,
  "l3_features_latency_ms": 3.1,
  "l4_regime_latency_ms": 45.2,
  "l5_calibration_latency_ms": 8.7,
  "l6_optimization_latency_ms": 120.5,
  "l7_execution_latency_ms": 25.3,
  "total_decision_latency_ms": 220.3,
  "calibration_brier_score": 0.18,
  "calibration_confidence": 0.85
}
```

---


## Positions

### `GET /positions`

Get current open positions.

**Response:**
```json
{
  "positions": {
    "BTCUSDT": {
      "symbol": "BTCUSDT",
      "positionAmt": "0.001",
      "entryPrice": "80732.80",
      "markPrice": "80805.96",
      "unrealizedProfit": "0.05",
      "percentage": "0.09%",
      "side": "LONG"
    },
    "ETHUSDT": {
      "symbol": "ETHUSDT",
      "positionAmt": "0.015",
      "entryPrice": "2285.51",
      "markPrice": "2287.79",
      "unrealizedProfit": "0.03",
      "percentage": "0.10%",
      "side": "LONG"
    }
  },
  "count": 2,
  "max": 10,
  "total_notional": 504.27,
  "timestamp": "2026-05-12T10:17:05.192761"
}
```

**Fields:**
| Field | Type | Description |
|-------|------|-------------|
| `positions` | object | Symbol to position details mapping |
| `count` | int | Number of open positions |
| `max` | int | Maximum allowed positions |
| `total_notional` | float | Total notional value of all positions (USDT) |
| `timestamp` | string | Timestamp of the data |

Each position object contains:
| Field | Type | Description |
|-------|------|-------------|
| `symbol` | string | Trading pair symbol |
| `positionAmt` | string | Position amount (positive for LONG, negative for SHORT) |
| `entryPrice` | string | Average entry price |
| `markPrice` | string | Current mark price |
| `unrealizedProfit` | string | Unrealized profit/loss (USDT) |
| `percentage` | string | Unrealized profit/loss percentage |
| `side` | string | Position side: "LONG" or "SHORT" |

**Curl Example:**
```bash
curl http://localhost:8002/positions
```

---

## Margin

### `GET /margin`

Get current margin and account information.

**Response:**
```json
{
  "total_balance": 4999.81,
  "available_balance": 4999.79839503,
  "margin_used": 0.0,
  "margin_ratio": 999.0,
  "risk_level": "SAFE",
  "unrealized_pnl": 0.9341314,
  "realized_pnl": 0.0,
  "emergency_stop": false,
  "daily_pnl": 0.0,
  "daily_limit": -30.0,
  "peak_equity": 5000.71169633,
  "current_equity": 0.9441314,
  "api_failures": 0
}
```

**Fields:**
| Field | Type | Description |
|-------|------|-------------|
| `total_balance` | float | Total wallet balance (USDT) |
| `available_balance` | float | Available balance for trading (USDT) |
| `margin_used` | float | Margin currently used for positions (USDT) |
| `margin_ratio` | float | Margin safety ratio (higher is safer) |
| `risk_level` | string | Risk level: "SAFE", "CAUTION", "WARNING", "DANGER", "LIQUIDATION" |
| `unrealized_pnl` | float | Total unrealized profit/loss (USDT) |
| `realized_pnl` | float | Total realized profit/loss (USDT) |
| `emergency_stop` | boolean | Whether emergency stop is active |
| `daily_pnl` | float | Today's realized profit/loss (USDT) |
| `daily_limit` | float | Daily loss limit (USDT) |
| `peak_equity` | float | Highest equity value reached |
| `current_equity` | float | Current equity (total_balance + |unrealized_pnl|) |
| `api_failures` | int | Number of consecutive API failures |

**Curl Example:**
```bash
curl http://localhost:8002/margin
```

---

## Signals

### `GET /signals`

Get latest trading signals generated by the strategy.

**Response:**
```json
{
  "signals": [
    {
      "symbol": "SOLUSDT",
      "direction": "LONG",
      "quantity": 0.500000,
      "price": 100.0000,
      "notional": 50.00,
      "expected_return": 0.001181,
      "confidence": 0.75
    },
    {
      "symbol": "ADAUSDT",
      "direction": "LONG",
      "quantity": 0.500000,
      "price": 100.0000,
      "notional": 50.00,
      "expected_return": 0.000284,
      "confidence": 0.72
    }
  ],
  "count": 2,
  "top_return": 0.001181,
  "timestamp": "2026-05-12T11:58:23.594000"
}
```

**Fields:**
| Field | Type | Description |
|-------|------|-------------|
| `signals` | array | List of signal objects |
| `count` | int | Number of signals generated |
| `top_return` | float | Highest absolute expected return among signals |
| `timestamp` | string | Timestamp when signals were generated |

Each signal object contains:
| Field | Type | Description |
|-------|------|-------------|
| `symbol` | string | Trading pair symbol |
| `direction` | string | Trade direction: "LONG" or "SHORT" |
| `quantity` | float | Suggested quantity to trade |
| `price` | float | Current market price |
| `notional` | float | Position notional value in USDT |
| `expected_return` | float | Expected return as decimal (e.g., 0.001 = 0.1%) |
| `confidence` | float | Signal confidence score (0-1) |

**Curl Example:**
```bash
curl http://localhost:8002/signals
```

---

## Gates

### `GET /gates`

Get latest gate evaluation results from the optimization process.

**Response:**
```json
{
  "gates": [
    {
      "gate": "G1-CAPACITY",
      "status": "ENABLED",
      "message": "n_open=2<10 → CONTINUE",
      "blocking": false
    },
    {
      "gate": "G2-MARGIN",
      "status": "ENABLED",
      "message": "risk=SAFE → CONTINUE",
      "blocking": false
    },
    {
      "gate": "G3-NOTIONAL",
      "status": "BLOCKED",
      "message": "$504.27>$500.00 → BLOCKED",
      "blocking": true
    }
  ],
  "timestamp": "2026-05-12T12:12:41.911000"
}
```

**Fields:**
| Field | Type | Description |
|-------|------|-------------|
| `gates` | array | List of gate evaluation results |
| `timestamp` | string | Timestamp of gate evaluation |

Each gate object contains:
| Field | Type | Description |
|-------|------|-------------|
| `gate` | string | Gate identifier (G1-G9) |
| `status` | string | Gate status: "ENABLED" or "BLOCKED" |
| `message` | string | Human-readable description of gate evaluation |
| `blocking` | boolean | Whether this gate blocks new signal execution |

**Gate Definitions:**
| Gate | Description |
|------|-------------|
| G1-CAPACITY | Checks if max positions limit reached |
| G2-MARGIN | Checks if margin risk level is too high |
| G3-NOTIONAL | Checks if portfolio notional exceeds limit |
| G4-CIRCUIT | Checks if daily loss limit approached |
| G5-QUALITY | Checks if signal quality meets threshold |
| G6-CONFLICT | Checks for direction conflicts with existing positions |
| G7-PRICE | Checks if valid price data available |
| G8-MIN_NOTIONAL | Checks if position meets minimum notional |
| G9-BUDGET | Checks if remaining budget sufficient |

**Curl Example:**
```bash
curl http://localhost:8002/gates
```
## Performance Summary

### `GET /performance/summary`

Get aggregated performance metrics.

**Response:**
```json
{
  "total_trades": 47,
  "winning_trades": 31,
  "losing_trades": 16,
  "win_rate": 65.96,
  "gross_profit": 156.32,
  "gross_loss": 72.45,
  "net_profit": 83.87,
  "profit_factor": 2.16,
  "expectancy": 1.78,
  "avg_win": 5.04,
  "avg_loss": 4.53,
  "largest_win": 12.50,
  "largest_loss": 8.20,
  "avg_holding_time": 1847.32,
  "sharpe_ratio": 1.45,
  "sortino_ratio": 1.82,
  "max_drawdown": -15.20,
  "calmar_ratio": 0.95,
  "current_streak": 3,
  "max_streak": 7,
  "last_updated": "2026-05-11T15:30:00.000000",
  "sample_size_adequate": true,
  "confidence_interval": {
    "lower": 0.58,
    "upper": 0.74
  }
}
```

**Fields:**
| Field | Type | Description |
|-------|------|-------------|
| `total_trades` | int | Total closed trades |
| `winning_trades` | int | Trades with positive P&L |
| `losing_trades` | int | Trades with negative P&L |
| `win_rate` | float | Percentage of winning trades |
| `gross_profit` | float | Total profit (USDT) |
| `gross_loss` | float | Total loss (USDT) |
| `net_profit` | float | gross_profit - gross_loss |
| `profit_factor` | float | gross_profit / gross_loss |
| `expectancy` | float | Expected return per trade |
| `avg_win` | float | Average winning trade amount |
| `avg_loss` | float | Average losing trade amount |
| `largest_win` | float | Biggest winning trade |
| `largest_loss` | float | Biggest losing trade |
| `avg_holding_time` | float | Average seconds in position |
| `sharpe_ratio` | float | Risk-adjusted return |
| `sortino_ratio` | float | Downside-adjusted return |
| `max_drawdown` | float | Maximum peak-to-trough |
| `calmar_ratio` | float | Return / max_drawdown |
| `current_streak` | int | Current consecutive wins/losses |
| `max_streak` | int | Longest streak |
| `sample_size_adequate` | bool | Sufficient trades for statistics |
| `confidence_interval` | object | 95% CI for win rate |

---

## Performance Trades

### `GET /performance/trades`

Get recent closed trades.

**Query Parameters:**
| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `limit` | int | 100 | Max trades to return |

**Response:**
```json
{
  "trades": [
    {
      "symbol": "BTCUSDT",
      "side": "BUY",
      "quantity": 0.001,
      "entry_price": 45000.00,
      "exit_price": 45500.00,
      "entry_time": "2026-05-10T12:00:00.000000",
      "exit_time": "2026-05-10T14:30:00.000000",
      "pnl": 0.50,
      "exit_reason": "TAKE_PROFIT",
      "confidence": 0.82,
      "regime_at_entry": 0,
      "regime_at_exit": 0,
      "holding_period_seconds": 9000.0,
      "trade_id": "trade_2026_001"
    }
  ],
  "total_count": 47,
  "returned_count": 1
}
```

**Exit Reasons:**
| Value | Description |
|-------|-------------|
| `STOP_LOSS` | Hit stop loss price |
| `TAKE_PROFIT` | Hit take profit price |
| `MANUAL_CLOSE` | Manually closed |
| `EMERGENCY_CLOSE` | Emergency liquidation |
| `TIMEOUT` | Held past max time |

---

## Performance by Symbol

### `GET /performance/by-symbol`

Get performance metrics broken down by trading symbol.

**Response:**
```json
{
  "BTCUSDT": {
    "total_trades": 12,
    "winning_trades": 8,
    "losing_trades": 4,
    "win_rate": 66.67,
    "total_pnl": 24.50,
    "avg_win": 4.20,
    "avg_loss": 3.80,
    "profit_factor": 2.21
  },
  "ETHUSDT": {
    "total_trades": 10,
    "winning_trades": 7,
    "losing_trades": 3,
    "win_rate": 70.00,
    "total_pnl": 18.30,
    "avg_win": 3.50,
    "avg_loss": 2.90,
    "profit_factor": 2.83
  }
}
```

---

## Performance by Regime

### `GET /performance/by-regime`

Get performance metrics broken down by market regime at entry.

**Response:**
```json
{
  "TRENDING": {
    "regime_id": 0,
    "total_trades": 20,
    "winning_trades": 15,
    "losing_trades": 5,
    "win_rate": 75.00,
    "total_pnl": 45.60,
    "avg_win": 4.20,
    "avg_loss": 3.50,
    "profit_factor": 3.90
  },
  "MEAN_REVERSION": {
    "regime_id": 1,
    "total_trades": 15,
    "winning_trades": 9,
    "losing_trades": 6,
    "win_rate": 60.00,
    "total_pnl": 22.10,
    "avg_win": 3.80,
    "avg_loss": 4.10,
    "profit_factor": 1.39
  },
  "VOLATILITY_SHOCK": {
    "regime_id": 2,
    "total_trades": 8,
    "winning_trades": 5,
    "losing_trades": 3,
    "win_rate": 62.50,
    "total_pnl": 12.80,
    "avg_win": 5.20,
    "avg_loss": 4.80,
    "profit_factor": 1.81
  },
  "LIQUIDITY_STRESS": {
    "regime_id": 3,
    "total_trades": 4,
    "winning_trades": 2,
    "losing_trades": 2,
    "win_rate": 50.00,
    "total_pnl": 3.40,
    "avg_win": 3.20,
    "avg_loss": 2.50,
    "profit_factor": 1.28
  }
}
```

---

## Trigger Retrain

### `POST /trigger-retrain`

Force model retraining.

**Response:**
```json
{
  "status": "retrain_triggered",
  "retrain_count": 5
}
```

**Curl Example:**
```bash
curl -X POST http://localhost:8000/trigger-retrain
```

---

## Checkpoint

### `POST /checkpoint`

Force state snapshot save.

**Response:**
```json
{
  "status": "checkpoint_saved",
  "cycle": 42
}
```

**Curl Example:**
```bash
curl -X POST http://localhost:8000/checkpoint
```

---

## WebSocket Live Stream

### `WS /ws/live`

Real-time allocation stream via WebSocket.

**Connection:**
```javascript
const ws = new WebSocket('ws://localhost:8000/ws/live');
```

**Server Message (every 2 seconds):**
```json
{
  "timestamp": "2026-05-11T15:30:00.000000",
  "allocations": {
    "BTCUSDT": 0.15,
    "ETHUSDT": 0.12,
    "BNBUSDT": 0.08
  },
  "regime": 0,
  "phase": "synthetic",
  "real_trades": 0
}
```

**JavaScript Example:**
```javascript
const ws = new WebSocket('ws://localhost:8000/ws/live');

ws.onopen = () => {
  console.log('Connected to live stream');
};

ws.onmessage = (event) => {
  const data = JSON.parse(event.data);
  console.log('Regime:', data.regime);
  console.log('Allocations:', data.allocations);
  console.log('Phase:', data.phase);
};

ws.onclose = () => {
  console.log('Disconnected');
};
```

**Python Example:**
```python
import asyncio
import websockets

async def main():
    async for websocket in websockets.connect('ws://localhost:8000/ws/live'):
        try:
            data = await websocket.recv()
            print(data)
        except websockets.exceptions.ConnectionClosed:
            break

asyncio.run(main())
```

---

## Error Responses

All endpoints may return error responses:

**503 Service Unavailable:**
```json
{
  "status": "not_initialized"
}
```
System is starting or not yet ready.

**500 Internal Server Error:**
```json
{
  "error": "performance metrics not available"
}
```
Requested resource not available.

---

## Rate Limits

| Endpoint | Limit |
|----------|-------|
| All GET endpoints | 60 requests/minute |
| All POST endpoints | 10 requests/minute |
| WebSocket | Unlimited |

---

## Examples

### Health Check Loop

```bash
while true; do
  curl -s http://localhost:8000/health
  echo ""
  sleep 5
done
```

### Monitor Performance

```bash
watch -n 10 'curl -s http://localhost:8000/performance/summary | python3 -m json.tool'
```

### Get Current Regime

```bash
curl -s http://localhost:8000/regime | python3 -m json.tool
```

### Monitor Allocations in Real-time

```python
import asyncio
import websockets
import json

async def monitor():
    async for ws in websockets.connect('ws://localhost:8000/ws/live'):
        async for msg in ws:
            data = json.loads(msg)
            print(f"Regime: {data['regime']} | Phase: {data['phase']}")
            for sym, weight in data['allocations'].items():
                if weight > 0.1:
                    print(f"  {sym}: {weight:.2%}")

asyncio.run(monitor())
```