# Futures Mode Guide

Comprehensive guide to running the Adaptive Allocator in futures trading mode.

## Overview

Futures mode enables USDT-Margined futures trading on Binance with:
- Configurable leverage (1x-125x)
- Automatic Stop Loss / Take Profit placement
- Real-time margin monitoring
- Emergency position liquidation on loss limits

## How Futures Mode Differs from Spot Mode

| Feature | Spot Mode | Futures Mode |
|---------|-----------|--------------|
| Leverage | 1x only | 1x-125x (configurable) |
| SL/TP | Manual | Auto-placed on entry |
| Margin | N/A | Real-time monitoring |
| Emergency Close | N/A | Automatic on daily loss |
| Position Entry | Spot orders | Market orders with qty calc |
| Order Types | Standard | MARKET + STOP + TAKE_PROFIT |

## Architecture

```
Decision Loop (60s)
    ↓
optimize_futures() → returns list[tuple(symbol, qty, direction)]
    ↓
Submit Market Order → fill via WS → place SL + TP
    ↓
Position Monitor (2s) → track P&L → close on SL/TP
    ↓
Track Trade Performance → update metrics
```

## Configuration

Edit `config/exchanges.toml` for futures-specific settings.

### Risk Parameters

```toml
[futures.risk]
leverage = 20              # Per-symbol leverage (1-125)
max_position_notional = 50.0   # Max $ value per position
max_portfolio_notional = 500.0 # Total portfolio cap
stop_loss_dollar = 2.0         # Stop loss in USDT
take_profit_dollar = 4.0      # Take profit in USDT
min_notional = 50.0            # Minimum order value
max_positions = 10             # Max concurrent positions
emergency_stop_pnl = -30.0    # Daily loss limit (USDT)
liquidation_buffer = 0.50      # Margin ratio buffer
auto_resume = true             # Auto-resume after cooldown
cooldown_hours = 24            # Cooldown period after emergency stop
```

### Symbol Configuration

```toml
[futures.symbols]
BTCUSDT = 20    # 20x leverage for BTC
ETHUSDT = 20    # 20x leverage for ETH
BNBUSDT = 20
SOLUSDT = 20
XRPUSDT = 20
ADAUSDT = 20
DOGEUSDT = 20
AVAXUSDT = 20
DOTUSDT = 20
```

### Exchange URLs

```toml
[futures.testnet]
rest_url = "https://testnet.binancefuture.com"
ws_market_url = "wss://stream.binancefuture.com"
ws_private_url = "wss://stream.binancefuture.com/ws"

[futures.mainnet]
rest_url = "https://fapi.binance.com"
ws_market_url = "wss://fstream.binance.com"
ws_private_url = "wss://fstream.binance.com/ws"
```

## Position Lifecycle

### 1. Entry Decision

Every 60 seconds, the decision loop evaluates:

- Market regime (TRENDING, MEAN_REVERSION, VOLATILITY_SHOCK, LIQUIDITY_STRESS)
- Regime stability score
- Calibration edge probability
- Current positions and margin state
- Max loss remaining (daily limit - current daily P&L)

```python
decisions = optimizer.optimize_futures(
    regime_probs=regime_probs,
    expected_returns=expected_returns,
    current_positions=futures_positions,
    margin_state=margin_state,
    max_loss_remaining=max_loss_remaining,
    regime=regime,
    regime_stability=stability,
    prices=prices,
    futures_config=fc,
)
# Returns: [(symbol, qty, direction), ...]
```

### 2. Order Submission

For each decision:

1. Calculate quantity based on `max_position_notional`
2. Round to exchange lot size
3. Submit MARKET order
4. Wait for fill confirmation via WebSocket

```python
# Round qty to step size
step = lot_sizes[sym].step_size
qty = -(-qty // step) * step  # ceil division
qty = max(qty, min_qty)

# Submit market order
order = await futures_order_mgr.submit_market(sym, side, qty)
```

### 3. SL/TP Placement

On fill confirmation, SL and TP orders are placed:

```python
if direction == "LONG":
    stop_price = entry_price * (1 - sl_pct)   # 10% below entry
    tp_price = entry_price * (1 + tp_pct)     # 20% above entry
else:  # SHORT
    stop_price = entry_price * (1 + sl_pct)   # 10% above entry
    tp_price = entry_price * (1 - tp_pct)    # 20% below entry

await futures_order_mgr.submit_stop(sym, stop_side, qty, stop_price)
await futures_order_mgr.submit_take_profit(sym, tp_side, qty, tp_price)
```

### 4. Position Monitoring

Position monitor runs every 2 seconds:

- Fetch current positions from exchange
- Calculate unrealized P&L per position
- Check for SL/TP triggers
- Update daily P&L tracking
- Check circuit breaker conditions

```python
# Calculate P&L percentage
pnl_pct = ((mark - entry) / entry) * 100

# Update daily P&L
realized_change = total_realized - last_realized_pnl
daily_pnl += realized_change

# Check emergency stop
if daily_pnl <= emergency_stop_pnl:
    emergency_stop = True
    await emergency_close_all()
```

### 5. Exit Conditions

A position exits when:

| Condition | Action |
|-----------|--------|
| Stop loss hit | Market close at SL price |
| Take profit hit | Market close at TP price |
| Manual close | Via emergency close or API |
| Daily loss limit | All positions closed |
| 3 consecutive API failures | Emergency stop |

## Emergency Close Behavior

When emergency close triggers:

1. **Cancel all pending orders** for each symbol
2. **Close all positions** (opposite side, full quantity)
3. **Log each close** with symbol, side, quantity
4. **Clear positions dict** and SL/TP tracking set
5. **Set circuit breaker** to prevent new entries

```python
async def _futures_emergency_close_all(self):
    # Fetch current positions
    positions_raw = await self.futures_rest.get_positions()
    
    for p in positions_raw:
        amt = float(p.get("positionAmt", 0))
        if abs(amt) <= 0:
            continue
        
        side = "LONG" if amt > 0 else "SHORT"
        
        # Cancel pending orders
        await self.futures_order_mgr.cancel_all(sym)
        
        # Close position
        await self.futures_order_mgr.close_position(sym, side, amt)
    
    # Clear state
    self.futures_positions.clear()
    self._futures_sltp_placed.clear()
```

## WebSocket Connections

Futures mode uses two WebSocket connections:

### 1. Market Data WebSocket

```python
futures_market_stream = BinanceFuturesMarketStream(
    ws_market_url="wss://stream.binancefuture.com",
    symbols=self.symbols,
)
futures_market_stream.on_tick = self._on_ws_tick
futures_market_stream.on_book = self._on_ws_book
```

Provides:
- Real-time price ticks
- Order book updates
- Enables live feature extraction

### 2. User Data WebSocket

```python
listen_key_mgr = ListenKeyManager(futures_rest)
await listen_key_mgr.start()

futures_ws = BinanceFuturesWebSocket(
    ws_private_url="wss://stream.binancefuture.com/ws",
    listen_key=listen_key_mgr.key,
)
futures_ws.on_balance_update = self._on_ws_balance_update
futures_ws.on_position_update = self._on_ws_position_update
futures_ws.on_order_update = self._on_ws_order_update
```

Provides:
- Balance updates
- Position changes
- Order fills and updates

## Margin Monitoring

Real-time margin state calculation:

```python
# Get account info
account = await futures_rest.get_account_info()
total_wallet = float(account.get("totalWalletBalance", 0))
total_unrealized = float(account.get("totalUnrealizedProfit", 0))

# Calculate margin used
margin_used = sum(
    abs(float(p.get("positionAmt", 0))) * float(p.get("markPrice", 0)) / leverage
    for p in positions_raw
)

# Calculate margin level
margin_level = total_wallet / margin_used if margin_used > 0 else 999.0

# Determine risk level
if margin_level < 1.5:
    risk = RiskLevel.LIQUIDATION
elif margin_level < 2.0:
    risk = RiskLevel.DANGER
elif margin_level < 3.0:
    risk = RiskLevel.CAUTION
else:
    risk = RiskLevel.SAFE
```

## Running Futures Mode

### Via CLI

```bash
# All symbols, testnet
python3 -m adaptive_allocator futures --mode testnet --api --port 8000

# Custom symbols
python3 -m adaptive_allocator futures --mode testnet --symbols BTCUSDT ETHUSDT SOLUSDT --api

# Verbose logging
python3 -m adaptive_allocator futures --mode testnet --api --verbose
```

### Via Script

```bash
bash scripts/run_futures.sh
```

### Via API (Background)

```python
from src.adaptive_allocator.core.loop_controller import AdaptiveAllocator
from src.adaptive_allocator.config import Config

config = Config()
system = AdaptiveAllocator.create_futures(
    symbols=["BTCUSDT", "ETHUSDT", "SOLUSDT"],
    config=config.risk,
    layer_config=config.layer,
    futures_config=config.futures,
)

await system.run_futures()
```

## Monitoring

### API Endpoints

| Endpoint | Description |
|----------|-------------|
| `GET /status` | Running status, symbols, bootstrap phase |
| `GET /performance/summary` | Win rate, profit factor, expectancy |
| `GET /performance/trades` | Recent closed trades |
| `GET /performance/by-symbol` | Per-symbol breakdown |
| `WS /ws/live` | Real-time allocation stream |

### Log Files

- `logs/allocator.log` - System logs
- `logs/futures_<timestamp>.log` - Futures mode specific logs

### Binance Testnet Dashboard

View positions at: https://testnet.binancefuture.com

---

## Troubleshooting

### "Synthetic features + live exchange — skipping entry"

**Cause**: System is waiting for real market data WebSocket connection.

**Solution**:
1. Check WebSocket connections are established
2. Verify `ws_market_url` is correct in config
3. Check network connectivity to Binance

### Position not appearing on exchange

**Cause**: API keys incorrect or insufficient balance.

**Solution**:
1. Verify API keys in `config/exchanges.toml`
2. Check account balance via `/status` or Binance dashboard
3. Check leverage settings match exchange minimums

### "Error -4141: Symbol is closed"

**Cause**: Symbol has been delisted from testnet.

**Solution**:
1. Remove symbol from `[futures.symbols]` in config
2. Remove from `config/symbols.toml`
3. Restart the system

### SL/TP not placed

**Cause**: Order fill not received via WebSocket, or `_futures_sltp_placed` flag stuck.

**Solution**:
1. Check WebSocket order update handler
2. Verify ListenKey is active
3. Restart system to reset state

### Emergency stop triggered repeatedly

**Cause**: `emergency_stop_pnl` too tight for current volatility.

**Solution**:
1. Increase `emergency_stop_pnl` (e.g., -50.0)
2. Increase `cooldown_hours` to prevent rapid restarts
3. Check for API failures causing false triggers

---

## Best Practices

1. **Start with testnet** - Always test on testnet before mainnet
2. **Conservative leverage** - Start with 5x-10x before scaling to 20x
3. **Monitor daily P&L** - Watch the daily loss limit behavior
4. **Check SL/TP placement** - Verify orders appear on exchange dashboard
5. **Review logs** - Check `logs/futures_*.log` for order submission confirmations
6. **Track metrics** - Monitor `/performance/summary` for system health