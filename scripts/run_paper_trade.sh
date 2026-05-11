#!/bin/bash
# Paper trade launcher for Binance testnet
# Runs the adaptive allocator with live Binance WebSocket data

set -e

cd "$(dirname "$0")/.."

echo "========================================"
echo "Adaptive Allocator — Paper Trade Mode"
echo "========================================"
echo "Exchange: Binance Testnet"
echo "Mode: Paper Trade (simulated fills)"
echo ""

# Check dependencies
python3 -c "import numpy, scipy, cvxpy, pydantic, websockets, aiohttp, fastapi" 2>/dev/null || {
    echo "ERROR: Dependencies not installed. Run: bash scripts/install_deps.sh"
    exit 1
}

# Ensure logs directory exists
mkdir -p logs/snapshots

echo "Starting paper trade system..."
echo ""
echo "Endpoints:"
echo "  GET  http://localhost:8000/status        — System health"
echo "  GET  http://localhost:8000/allocations   — Current portfolio weights"
echo "  GET  http://localhost:8000/regime        — Current regime distribution"
echo "  GET  http://localhost:8000/metrics       — Prometheus-format metrics"
echo "  POST http://localhost:8000/trigger-retrain"
echo "  POST http://localhost:8000/checkpoint"
echo "  WS   ws://localhost:8000/ws/live         — Live updates"
echo ""
echo "Press Ctrl+C to stop"
echo "========================================"

python3 -m adaptive_allocator run --mode testnet --api --port 8000 --symbols BTCUSDT ETHUSDT BNBUSDT SOLUSDT XRPUSDT ADAUSDT DOGEUSDT AVAXUSDT DOTUSDT MATICUSDT