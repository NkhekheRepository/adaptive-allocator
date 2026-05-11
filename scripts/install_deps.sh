#!/bin/bash
# Install dependencies for the adaptive allocator system

set -e

echo "========================================"
echo "Adaptive Allocator — Dependency Installer"
echo "========================================"

# Detect Python
if command -v python3 &> /dev/null; then
    PYTHON=python3
elif command -v python &> /dev/null; then
    PYTHON=python
else
    echo "ERROR: Python 3 not found. Please install Python 3.12+."
    exit 1
fi

echo "Python: $PYTHON ($($PYTHON --version))"

# Upgrade pip
$PYTHON -m pip install --upgrade pip --quiet

# Install dependencies
echo ""
echo "Installing core dependencies..."
$PYTHON -m pip install \
    numpy \
    scipy \
    cvxpy \
    pydantic \
    websockets \
    aiohttp \
    httpx \
    pandas \
    pyarrow \
    statsmodels \
    scikit-learn \
    fastapi \
    uvicorn \
    toml \
    structlog \
    hpack \
    --quiet

# Install optional dev dependencies
echo "Installing dev/test dependencies..."
$PYTHON -m pip install \
    pytest \
    pytest-asyncio \
    pytest-cov \
    ruff \
    mypy \
    --quiet

# Install hmmlearn separately (often requires build)
echo "Installing hmmlearn..."
$PYTHON -m pip install hmmlearn --quiet || echo "WARNING: hmmlearn installation failed. Regime inference may use fallback."

# Verify key imports
echo ""
echo "Verifying key dependencies..."
$PYTHON -c "import numpy; import scipy; import cvxpy; import pydantic; import websockets; import aiohttp; import pandas; import statsmodels; import sklearn; import fastapi; print('All core dependencies OK')"

# Check optional
$PYTHON -c "import hmmlearn; print('hmmlearn OK')" 2>/dev/null || echo "hmmlearn not available (regime inference will use fallback)"

echo ""
echo "========================================"
echo "Installation complete!"
echo "========================================"
