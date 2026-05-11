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
