"""Infrastructure: persistence (snapshots + time-series), observability, and replay engine."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import structlog


@dataclass
class SnapshotStore:
    symbols: list[str]
    state: dict[str, Any] = field(default_factory=dict)
    cycle_count: int = 0
    snapshot_interval: int = 300
    _snapshot_dir: Path = Path("logs/snapshots")
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    @classmethod
    def create(cls, symbols: list[str], snapshot_interval: int = 300):
        store = cls(symbols=symbols, snapshot_interval=snapshot_interval)
        store._snapshot_dir.mkdir(parents=True, exist_ok=True)
        return store

    async def save(self, system_state: dict[str, Any]):
        async with self._lock:
            self.cycle_count += 1
            self.state = system_state.copy()
            if self.cycle_count % self.snapshot_interval == 0:
                await self._persist_to_disk()

    async def _persist_to_disk(self):
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        path = self._snapshot_dir / f"snapshot_{ts}.json"
        data = {
            "cycle": self.cycle_count,
            "timestamp": ts,
            "symbols": self.symbols,
            "state": json.dumps(self.state, default=str),
        }
        with open(path, "w") as f:
            json.dump(data, f, default=str)

    async def load_latest(self) -> Optional[dict[str, Any]]:
        files = sorted(self._snapshot_dir.glob("snapshot_*.json"), reverse=True)
        if not files:
            return None
        try:
            with open(files[0]) as f:
                data = json.load(f)
            return json.loads(data["state"])
        except Exception:
            return None

    async def checkpoint(self):
        await self._persist_to_disk()


@dataclass
class CircularBuffer:
    max_size: int
    data: list = field(default_factory=list)

    def append(self, item):
        self.data.append(item)
        if len(self.data) > self.max_size:
            self.data.pop(0)

    def last(self, n: int = 1):
        return self.data[-n:]

    def mean(self) -> float:
        return float(np.mean(self.data)) if self.data else 0.0

    def std(self) -> float:
        return float(np.std(self.data)) if self.data else 0.0


@dataclass
class Observability:
    logger: Any
    metrics: dict[str, CircularBuffer] = field(default_factory=dict)
    trace_log: list[dict] = field(default_factory=list)
    max_trace: int = 10000

    @classmethod
    def create(cls):
        structlog.configure(
            processors=[structlog.processors.TimeStamper(fmt="iso"), structlog.processors.add_log_level, structlog.processors.JSONRenderer()],
            wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
            context_class=dict,
            logger_factory=structlog.PrintLoggerFactory(),
        )
        return cls(logger=structlog.get_logger("allocator"))

    def metric(self, name: str, value: float):
        if name not in self.metrics:
            self.metrics[name] = CircularBuffer(max_size=1000)
        self.metrics[name].append(value)

    def trace(self, layer: str, duration_ms: float, metadata: dict = None):
        entry = {
            "layer": layer,
            "duration_ms": duration_ms,
            "timestamp": datetime.utcnow().isoformat(),
            **(metadata or {}),
        }
        self.trace_log.append(entry)
        if len(self.trace_log) > self.max_trace:
            self.trace_log.pop(0)

    def get_metric(self, name: str) -> dict:
        buf = self.metrics.get(name, CircularBuffer(1))
        return {"mean": buf.mean(), "std": buf.std(), "count": len(buf.data)}


@dataclass
class ReplayEngine:
    source_data: list[dict] = field(default_factory=list)
    current_index: int = 0
    replay_speed: float = 1.0
    started_at: Optional[datetime] = None

    @classmethod
    def create(cls):
        return cls()

    def load_parquet(self, path: Path) -> bool:
        try:
            import pandas as pd
            df = pd.read_parquet(path)
            self.source_data = df.to_dict("records")
            return True
        except Exception:
            return False

    def load_json(self, path: Path) -> bool:
        try:
            with open(path) as f:
                self.source_data = json.load(f)
            return True
        except Exception:
            return False

    def reset(self):
        self.current_index = 0

    def next(self) -> Optional[dict]:
        if self.current_index >= len(self.source_data):
            return None
        item = self.source_data[self.current_index]
        self.current_index += 1
        return item

    def replay_all(self, processor: Any):
        self.reset()
        for item in self.source_data:
            processor(item)

    def current_position(self) -> int:
        return self.current_index

    def progress(self) -> float:
        if not self.source_data:
            return 0.0
        return self.current_index / len(self.source_data)
