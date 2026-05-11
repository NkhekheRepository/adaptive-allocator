#!/bin/bash
# Quick launcher for testnet mode

set -e

cd "$(dirname "$0")/.."

echo "========================================"
echo "Adaptive Allocator — Testnet Launcher"
echo "========================================"

# Check dependencies
python3 -c "import numpy, scipy, cvxpy, pydantic, websockets, aiohttp, fastapi" 2>/dev/null || {
    echo "ERROR: Dependencies not installed. Run: bash scripts/install_deps.sh"
    exit 1
}

# Create logs directory
mkdir -p logs/snapshots

echo "Starting in TESTNET mode..."
echo "API: http://localhost:8000"
echo "WebSocket: ws://localhost:8000/ws/live"
echo ""
echo "Endpoints:"
echo "  GET  /status       — System health"
echo "  GET  /allocations  — Current portfolio weights"
echo "  GET  /regime       — Current regime distribution"
echo "  GET  /metrics      — Prometheus-format metrics"
echo "  POST /trigger-retrain"
echo "  POST /checkpoint"
echo ""
echo "Press Ctrl+C to stop"
echo "========================================"

python3 -m adaptive_allocator run --mode testnet --api --port 8000
