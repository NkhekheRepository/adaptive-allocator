#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
PROJECT_ROOT=$(pwd)

LOGS_DIR="${PROJECT_ROOT}/logs"
mkdir -p "${LOGS_DIR}"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="${LOGS_DIR}/futures_${TIMESTAMP}.log"

echo "========================================"
echo "  Adaptive Allocator - Futures Mode"
echo "  $(date)"
echo "========================================"
echo ""
echo "Starting system in futures mode..."
echo "  Log: ${LOG_FILE}"
echo ""

python3 -m adaptive_allocator futures \
    --mode testnet \
    --symbols BTCUSDT ETHUSDT BNBUSDT SOLUSDT XRPUSDT ADAUSDT DOGEUSDT AVAXUSDT DOTUSDT \
    --api \
    --port 8000 \
    --verbose 2>&1 | tee "${LOG_FILE}"
