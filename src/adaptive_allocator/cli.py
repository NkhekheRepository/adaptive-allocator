"""CLI entry point for the adaptive allocator system."""

from __future__ import annotations

import argparse
import asyncio
import logging
import signal
import sys
from pathlib import Path

from .config import Config, SymbolConfig
from .core.loop_controller import AdaptiveAllocator
from .infrastructure.api_server import start_server, set_system
from .infrastructure.observability import Observability, SnapshotStore


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler("logs/allocator.log")],
)
logger = logging.getLogger("allocator")


async def run_system(args):
    symbols = [s.name for s in args.symbols]
    logger.info(f"Initializing system mode={args.mode} symbols={symbols}")

    config = Config()
    layer_config = config.layer

    system = AdaptiveAllocator.create(
        symbols=symbols,
        config=config.risk,
        layer_config=layer_config,
        exchange_config=config.exchange,
    )

    observability = Observability.create()
    snapshot_store = SnapshotStore.create(symbols, config.layer.decision_interval_seconds * 300 // config.layer.decision_interval_seconds)
    system.observability = observability
    system.snapshot_store = snapshot_store

    if args.mode == "testnet":
        config.exchange.default_mode = "testnet"
        logger.info("Running on Binance TESTNET")
    elif args.mode == "mainnet":
        config.exchange.default_mode = "mainnet"
        logger.info("Running on Binance MAINNET")
    elif args.mode == "replay":
        logger.info("Running in REPLAY mode")
    elif args.mode == "synthetic":
        logger.info("Running in SYNTHETIC bootstrap mode")

    set_system(system)

    if args.api:
        asyncio.create_task(start_server(port=args.port))

    def signal_handler(sig, frame):
        logger.info("Shutdown signal received")
        system.running = False

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    try:
        await system.run(mode=args.mode)
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    finally:
        if snapshot_store:
            await snapshot_store.checkpoint()
        logger.info("System stopped")


async def run_futures_system(args):
    symbols = [s.name for s in args.symbols]
    logger.info(f"Initializing futures system symbols={symbols}")

    config = Config()
    futures_config = config.futures

    system = AdaptiveAllocator.create_futures(
        symbols=symbols,
        config=config.risk,
        layer_config=config.layer,
        futures_config=futures_config,
    )

    observability = Observability.create()
    snapshot_store = SnapshotStore.create(
        symbols, config.layer.decision_interval_seconds * 300 // config.layer.decision_interval_seconds
    )
    system.observability = observability
    system.snapshot_store = snapshot_store

    set_system(system)

    if args.api:
        asyncio.create_task(start_server(port=args.port))

    def signal_handler(sig, frame):
        logger.info("Shutdown signal received")
        system.running = False

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    try:
        await system.run_futures()
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    finally:
        await system._futures_emergency_close_all()
        if snapshot_store:
            await snapshot_store.checkpoint()
        logger.info("Futures system stopped")


def main():
    parser = argparse.ArgumentParser(description="POMDP Adaptive Capital Allocator")
    parser.add_argument("command", choices=["run", "futures", "replay", "calibrate", "retrain"], default="run")
    parser.add_argument("--mode", choices=["testnet", "mainnet", "synthetic", "replay"], default="testnet")
    parser.add_argument("--symbols", nargs="+", default=None)
    parser.add_argument("--data", type=str, default=None, help="Path to replay data file")
    parser.add_argument("--journal", type=str, default="logs/trade_journal.json", help="Path to trade journal")
    parser.add_argument("--port", type=int, default=8000, help="API server port")
    parser.add_argument("--api", action="store_true", help="Start API server")
    parser.add_argument("--no-api", dest="api", action="store_false", help="Skip API server")
    parser.add_argument("--verbose", action="store_true")

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    if args.symbols:
        config = Config()
        config.symbols = [
            SymbolConfig(name=s, tier=1, priority=i)
            for i, s in enumerate(args.symbols)
        ]
    else:
        config = Config()
        if not config.symbols:
            config.symbols = [
                SymbolConfig(name="BTCUSDT", tier=1, priority=1),
                SymbolConfig(name="ETHUSDT", tier=1, priority=2),
            ]
    args.symbols = config.symbols

    if args.command == "run":
        asyncio.run(run_system(args))
    elif args.command == "futures":
        asyncio.run(run_futures_system(args))
    elif args.command == "replay":
        logger.info(f"Replay mode data={args.data}")
    elif args.command == "calibrate":
        logger.info(f"Calibrate from journal journal={args.journal}")
    elif args.command == "retrain":
        logger.info("Manual retrain triggered")


if __name__ == "__main__":
    main()
