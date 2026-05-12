"""FastAPI REST server for the adaptive allocator system."""

from __future__ import annotations

import asyncio
import time
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from ..core.types import (
    BootstrapPhase,
    PositionLedger,
    SharedExecutionState,
    PerformanceMetrics,
    TradeRecord,
)
from ..infrastructure.observability import Observability
from ..config import Config


app = FastAPI(title="Adaptive Allocator API", version="0.1.0")

_system_ref: Optional[any] = None


def set_system(system):
    global _system_ref
    _system_ref = system


@app.get("/status")
async def status():
    if _system_ref is None:
        return JSONResponse({"status": "not_initialized"}, status_code=503)
    s = _system_ref.shared
    return {
        "status": "running" if _system_ref.running else "stopped",
        "symbols": _system_ref.symbols,
        "bootstrap_phase": _system_ref.bootstrap.phase.value if _system_ref.bootstrap else "unknown",
        "real_trades": s.real_trade_count if s else 0,
        "synthetic_trades": s.synthetic_trade_count if s else 0,
        "uptime_seconds": time.time() - s.loop_start_ts if s else 0,
    }


@app.get("/allocations")
async def allocations():
    if _system_ref is None:
        return JSONResponse({"error": "not_initialized"}, status_code=503)
    alloc = _system_ref.shared.target_alloc
    if alloc is None:
        return {"allocations": {}, "timestamp": datetime.utcnow().isoformat()}
    return {
        "allocations": {s: float(w) for s, w in zip(_system_ref.symbols, alloc.weights)},
        "confidence": float(alloc.confidence),
        "regime": int(alloc.regime),
        "expected_return": float(alloc.expected_return.mean()) if alloc.expected_return is not None else 0.0,
        "expected_risk": float(alloc.expected_risk),
        "timestamp": alloc.timestamp.isoformat() if hasattr(alloc.timestamp, 'isoformat') else str(alloc.timestamp),
    }


@app.get("/regime")
async def regime():
    if _system_ref is None:
        return JSONResponse({"error": "not_initialized"}, status_code=503)
    s = _system_ref.shared
    return {
        "regime_probs": [float(p) for p in s.current_state.regime_probs] if s and s.current_state else [0.25] * 4,
        "dominant_regime": int(s.current_regime) if s else 0,
        "stability": float(s.current_state.regime_stability) if s and s.current_state else 0.5,
        "regime_names": ["TRENDING", "MEAN_REVERSION", "VOLATILITY_SHOCK", "LIQUIDITY_STRESS"],
    }


@app.get("/metrics")
async def metrics():
    if _system_ref is None:
        return JSONResponse({"error": "not_initialized"}, status_code=503)
    obs = _system_ref.observability or Observability.create()
    return {name: obs.get_metric(name) for name in obs.metrics}


@app.get("/performance/summary")
async def performance_summary():
    """Get aggregated performance metrics."""
    if _system_ref is None:
        return JSONResponse({"error": "not_initialized"}, status_code=503)
    
    metrics = _system_ref.performance_metrics
    if metrics is None:
        return JSONResponse({"error": "performance metrics not available"}, status_code=503)
    
    return {
        "total_trades": metrics.total_trades,
        "winning_trades": metrics.winning_trades,
        "losing_trades": metrics.losing_trades,
        "win_rate": metrics.win_rate,
        "gross_profit": metrics.gross_profit,
        "gross_loss": metrics.gross_loss,
        "net_profit": metrics.net_profit,
        "profit_factor": metrics.profit_factor,
        "expectancy": metrics.expectancy,
        "avg_win": metrics.avg_win,
        "avg_loss": metrics.avg_loss,
        "largest_win": metrics.largest_win,
        "largest_loss": metrics.largest_loss,
        "avg_holding_time": metrics.avg_holding_time,
        "sharpe_ratio": metrics.sharpe_ratio,
        "sortino_ratio": metrics.sortino_ratio,
        "max_drawdown": metrics.max_drawdown,
        "calmar_ratio": metrics.calmar_ratio,
        "current_streak": metrics.current_streak,
        "max_streak": metrics.max_streak,
        "last_updated": metrics.last_updated.isoformat() if hasattr(metrics.last_updated, 'isoformat') else str(metrics.last_updated),
        "sample_size_adequate": metrics.sample_size_adequate,
        "confidence_interval": {
            "lower": metrics.confidence_interval_lower,
            "upper": metrics.confidence_interval_upper
        }
    }


@app.get("/performance/trades")
async def performance_trades(limit: int = 100):
    """Get recent closed trades."""
    if _system_ref is None:
        return JSONResponse({"error": "not_initialized"}, status_code=503)
    
    trades = _system_ref.position_history[-limit:] if _system_ref.position_history else []
    return {
        "trades": [
            {
                "symbol": t.symbol,
                "side": t.side.value,
                "quantity": t.quantity,
                "entry_price": t.entry_price,
                "exit_price": t.exit_price,
                "entry_time": t.entry_time.isoformat(),
                "exit_time": t.exit_time.isoformat(),
                "pnl": t.pnl,
                "exit_reason": t.exit_reason.value,
                "confidence": t.confidence,
                "regime_at_entry": t.regime_at_entry,
                "regime_at_exit": t.regime_at_exit,
                "holding_period_seconds": t.holding_period_seconds,
                "trade_id": t.trade_id
            }
            for t in trades
        ],
        "total_count": len(_system_ref.position_history) if _system_ref.position_history else 0,
        "returned_count": len(trades)
    }


@app.get("/performance/by-symbol")
async def performance_by_symbol():
    """Get performance metrics broken down by symbol."""
    if _system_ref is None:
        return JSONResponse({"error": "not_initialized"}, status_code=503)
    
    # Group trades by symbol
    symbol_stats = {}
    for trade in _system_ref.position_history:
        symbol = trade.symbol
        if symbol not in symbol_stats:
            symbol_stats[symbol] = {
                "trades": [],
                "wins": 0,
                "losses": 0,
                "total_pnl": 0.0
            }
        
        symbol_stats[symbol]["trades"].append(trade)
        if trade.pnl > 0:
            symbol_stats[symbol]["wins"] += 1
        else:
            symbol_stats[symbol]["losses"] += 1
        symbol_stats[symbol]["total_pnl"] += trade.pnl
    
    # Calculate metrics for each symbol
    result = {}
    for symbol, stats in symbol_stats.items():
        total = len(stats["trades"])
        if total > 0:
            win_rate = (stats["wins"] / total) * 100
            avg_win = sum(t.pnl for t in stats["trades"] if t.pnl > 0) / max(stats["wins"], 1)
            avg_loss = sum(abs(t.pnl) for t in stats["trades"] if t.pnl <= 0) / max(stats["losses"], 1)
            profit_factor = (sum(t.pnl for t in stats["trades"] if t.pnl > 0) / 
                           sum(abs(t.pnl) for t in stats["trades"] if t.pnl <= 0)) if sum(abs(t.pnl) for t in stats["trades"] if t.pnl <= 0) > 0 else 0.0
        else:
            win_rate = 0.0
            avg_win = 0.0
            avg_loss = 0.0
            profit_factor = 0.0
        
        result[symbol] = {
            "total_trades": total,
            "winning_trades": stats["wins"],
            "losing_trades": stats["losses"],
            "win_rate": win_rate,
            "total_pnl": stats["total_pnl"],
            "avg_win": avg_win,
            "avg_loss": avg_loss,
            "profit_factor": profit_factor
        }
    
    return result


@app.get("/performance/by-regime")
async def performance_by_regime():
    """Get performance metrics broken down by regime."""
    if _system_ref is None:
        return JSONResponse({"error": "not_initialized"}, status_code=503)
    
    # Group trades by regime at entry
    regime_stats = {}
    for trade in _system_ref.position_history:
        regime = trade.regime_at_entry
        if regime not in regime_stats:
            regime_stats[regime] = {
                "trades": [],
                "wins": 0,
                "losses": 0,
                "total_pnl": 0.0
            }
        
        regime_stats[regime]["trades"].append(trade)
        if trade.pnl > 0:
            regime_stats[regime]["wins"] += 1
        else:
            regime_stats[regime]["losses"] += 1
        regime_stats[regime]["total_pnl"] += trade.pnl
    
    # Calculate metrics for each regime
    result = {}
    for regime, stats in regime_stats.items():
        total = len(stats["trades"])
        if total > 0:
            win_rate = (stats["wins"] / total) * 100
            avg_win = sum(trade.pnl for trade in stats["trades"] if trade.pnl > 0) / max(stats["wins"], 1)
            avg_loss = sum(abs(trade.pnl) for t in stats["trades"] if t.pnl <= 0) / max(stats["losses"], 1)
            profit_factor = (sum(trade.pnl for trade in stats["trades"] if trade.pnl > 0) / 
                           sum(abs(trade.pnl) for trade in stats["trades"] if trade.pnl <= 0)) if sum(abs(trade.pnl) for t in stats["trades"] if t.pnl <= 0) > 0 else 0.0
        else:
            win_rate = 0.0
            avg_win = 0.0
            avg_loss = 0.0
            profit_factor = 0.0
        
        regime_names = ["TRENDING", "MEAN_REVERSION", "VOLATILITY_SHOCK", "LIQUIDITY_STRESS"]
        regime_name = regime_names[regime] if 0 <= regime < len(regime_names) else f"REGIME_{regime}"
        
        result[regime_name] = {
            "regime_id": regime,
            "total_trades": total,
            "winning_trades": stats["wins"],
            "losing_trades": stats["losses"],
            "win_rate": win_rate,
            "total_pnl": stats["total_pnl"],
            "avg_win": avg_win,
            "avg_loss": avg_loss,
            "profit_factor": profit_factor
        }
    
    return result


@app.post("/trigger-retrain")
async def trigger_retrain():
    if _system_ref is None:
        return JSONResponse({"error": "not_initialized"}, status_code=503)
    _system_ref.retrain_trigger.trigger_manual()
    return {"status": "retrain_triggered", "retrain_count": _system_ref.retrain_trigger.retrain_count}


@app.post("/checkpoint")
async def checkpoint():
    if _system_ref is None:
        return JSONResponse({"error": "not_initialized"}, status_code=503)
    await _system_ref.snapshot_store.checkpoint()
    return {"status": "checkpoint_saved", "cycle": _system_ref.snapshot_store.cycle_count}


@app.get("/positions")
async def positions():
    if _system_ref is None:
        return {"status": "not_initialized"}
    fp = getattr(_system_ref, 'futures_positions', {})
    positions_out = {}
    for sym, pos in fp.items():
        amt = 0.0
        if isinstance(pos, dict):
            amt = float(pos.get('positionAmt', 0))
            if amt != 0:
                positions_out[sym] = {
                    "amt": amt,
                    "entry": float(pos.get('entryPrice', 0)),
                    "mark": float(pos.get('markPrice', 0)),
                    "unrealized_pnl": float(pos.get('unrealizedProfit', 0)),
                    "side": "LONG" if amt > 0 else "SHORT",
                }
        elif hasattr(pos, 'position_amt'):
            amt = pos.position_amt
            if amt != 0:
                positions_out[sym] = {
                    "amt": amt,
                    "entry": pos.entry_price,
                    "mark": pos.mark_price,
                    "unrealized_pnl": pos.unrealized_pnl,
                    "side": pos.position_side,
                }
    return {"positions": positions_out, "count": len(positions_out), "max": 10}


@app.get("/margin")
async def margin():
    if _system_ref is None:
        return {"status": "not_initialized"}
    ms = getattr(_system_ref, 'margin_state', None)
    lc = getattr(_system_ref, 'liquidation_circuit', None)
    peak_equity = getattr(_system_ref, 'peak_equity', 0.0)
    current_equity = 0.0
    if ms:
        current_equity = ms.total_balance + ms.total_unrealized_pnl
    return {
        "total_balance": ms.total_balance if ms else 0.0,
        "available_balance": ms.available_balance if ms else 0.0,
        "margin_used": ms.margin_used if ms else 0.0,
        "margin_ratio": ms.margin_ratio if ms else 999.0,
        "risk_level": ms.risk_level.value if ms else "UNKNOWN",
        "unrealized_pnl": ms.total_unrealized_pnl if ms else 0.0,
        "realized_pnl": ms.total_realized_pnl if ms else 0.0,
        "emergency_stop": lc.emergency_stop if lc else False,
        "daily_pnl": lc.daily_pnl if lc else 0.0,
        "daily_limit": lc.daily_loss_limit if lc else -30.0,
        "peak_equity": peak_equity,
        "current_equity": current_equity,
        "api_failures": getattr(_system_ref, 'futures_api_failures', 0),
    }


@app.get("/signals")
async def signals():
    if _system_ref is None:
        return {"status": "not_initialized"}
    ri = getattr(_system_ref, 'regime_inference', None)
    feat = None
    if hasattr(_system_ref, 'shared'):
        feat = getattr(_system_ref.shared, 'current_features', None)
    regime_names = ["TRENDING", "MEAN_REVERSION", "VOLATILITY_SHOCK", "LIQUIDITY_STRESS"]
    if ri:
        regime_names = getattr(ri, 'regime_names', regime_names)
    regime_probs = [0.25, 0.25, 0.25, 0.25]
    regime_idx = 0
    if hasattr(_system_ref, 'shared'):
        cs = getattr(_system_ref.shared, 'current_state', None)
        if cs:
            rp = getattr(cs, 'regime_probs', None)
            if rp is not None:
                regime_probs = [float(p) for p in rp]
                regime_idx = int(np.argmax(rp)) if len(rp) else 0
    expected_returns = getattr(_system_ref, '_last_expected_returns', None)
    stability = 0.0
    if hasattr(_system_ref, 'shared'):
        cs = getattr(_system_ref.shared, 'current_state', None)
        if cs:
            stability = float(getattr(cs, 'regime_stability', 0.0))
    return {
        "regime": regime_idx,
        "regime_name": regime_names[regime_idx] if regime_idx < len(regime_names) else "UNKNOWN",
        "regime_probs": regime_probs,
        "regime_names": regime_names,
        "expected_returns": [float(e) for e in expected_returns] if expected_returns is not None else [],
        "symbols": _system_ref.symbols,
        "obi": [float(f) for f in feat.obi] if feat else [],
        "pressure": [float(f) for f in feat.pressure] if feat else [],
        "stability": stability,
    }


@app.get("/gates")
async def gates():
    if _system_ref is None:
        return {"status": "not_initialized"}
    fc = getattr(_system_ref, 'futures_config', None)
    lc = getattr(_system_ref, 'liquidation_circuit', None)
    ms = getattr(_system_ref, 'margin_state', None)
    fp = getattr(_system_ref, 'futures_positions', {})
    n_open = 0
    total_notional = 0.0
    for pos in fp.values():
        amt = float(pos.get('positionAmt', 0)) if isinstance(pos, dict) else getattr(pos, 'position_amt', 0)
        if amt != 0:
            n_open += 1
            mark = float(pos.get('markPrice', 0)) if isinstance(pos, dict) else getattr(pos, 'mark_price', 0)
            total_notional += abs(amt) * mark
    max_pos = getattr(fc, 'max_positions', 10) if fc else 10
    max_notional = getattr(fc, 'max_portfolio_notional', 500.0) if fc else 500.0
    risk_level = ms.risk_level.value if ms else "UNKNOWN"
    dd_blocked = False
    peak = getattr(_system_ref, 'peak_equity', 0.0)
    current = (ms.total_balance + ms.total_unrealized_pnl) if ms else 0.0
    if peak > 0:
        dd_pct = (peak - current) / peak
        max_dd = getattr(fc, 'max_drawdown_pct', 0.05) if fc else 0.05
        dd_blocked = dd_pct >= max_dd
    gates_out = {
        "G1_capacity": {"blocked": n_open >= max_pos, "n_open": n_open, "max": max_pos},
        "G2_margin": {"blocked": risk_level in ("DANGER", "LIQUIDATION"), "risk": risk_level},
        "G3_notional": {"blocked": total_notional >= max_notional, "total": total_notional, "cap": max_notional},
        "G4_circuit": {"blocked": getattr(lc, 'emergency_stop', False), "daily_pnl": getattr(lc, 'daily_pnl', 0.0), "daily_limit": getattr(lc, 'daily_loss_limit', -30.0)},
        "drawdown": {"blocked": dd_blocked, "peak": peak, "current": current},
    }
    return {"gates": gates_out, "all_blocked": all(g.get("blocked", False) for g in gates_out.values())}


@app.get("/health")
async def health():
    return {"status": "healthy", "timestamp": datetime.utcnow().isoformat()}


@app.websocket("/ws/live")
async def websocket_live(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            if _system_ref is None:
                await websocket.send_json({"error": "not_initialized"})
                break
            alloc = _system_ref.shared.target_alloc
            s = _system_ref.shared
            data = {
                "timestamp": datetime.utcnow().isoformat(),
                "allocations": {sym: float(w) for sym, w in zip(_system_ref.symbols, alloc.weights)} if alloc else {},
                "regime": int(s.current_regime) if s else 0,
                "phase": _system_ref.bootstrap.phase.value if _system_ref.bootstrap else "unknown",
                "real_trades": s.real_trade_count if s else 0,
            }
            await websocket.send_json(data)
            await asyncio.sleep(2)
    except WebSocketDisconnect:
        pass


async def start_server(host: str = "0.0.0.0", port: int = 8000):
    import uvicorn
    config = uvicorn.Config(app, host=host, port=port, log_level="info")
    server = uvicorn.Server(config)
    await server.serve()
