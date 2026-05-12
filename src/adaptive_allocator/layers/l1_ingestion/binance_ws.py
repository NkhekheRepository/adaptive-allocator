"""L1: Binance WebSocket ingestion, REST API client, order book tracker, and normalizer.

Also includes Binance Futures USDM REST client, ListenKey manager, and authenticated WebSocket.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import time as _time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

import aiohttp
import websockets
from websockets.exceptions import ConnectionClosed, ConnectionClosedError

from ...core.types import (
    FillEvent,
    FuturesOrder,
    FuturesOrderStatus,
    LivePrice,
    MarketTick,
    OrderBookLevel,
    OrderBookSnapshot,
    OrderSide,
)

logger = logging.getLogger("allocator")


def _sign_request(params: dict, secret: str, time_offset: int = 0) -> str:
    """HMAC-SHA256 sign Binance Futures signed requests."""
    timestamp = int(_time.time() * 1000) + time_offset
    params["timestamp"] = timestamp
    params["recvWindow"] = 60000
    sorted_params = sorted(params.items())
    query = "&".join(f"{k}={v}" for k, v in sorted_params)
    return hmac.new(secret.encode(), query.encode(), hashlib.sha256).hexdigest()


@dataclass
class Deduplicator:
    trade_ids: set[int] = field(default_factory=set)
    book_ids: set[int] = field(default_factory=set)
    max_size: int = 100_000

    def is_trade_duplicate(self, trade_id: int) -> bool:
        if trade_id in self.trade_ids:
            return True
        self.trade_ids.add(trade_id)
        if len(self.trade_ids) > self.max_size:
            self.trade_ids = set(sorted(self.trade_ids)[-self.max_size // 2 :])
        return False

    def is_book_duplicate(self, update_id: int) -> bool:
        if update_id in self.book_ids:
            return True
        self.book_ids.add(update_id)
        if len(self.book_ids) > self.max_size:
            self.book_ids = set(sorted(self.book_ids)[-self.max_size // 2 :])
        return False


@dataclass
class BinanceWebSocket:
    ws_url: str
    symbols: list[str]
    on_tick: Any = None
    on_book: Any = None
    on_fill: Any = None
    deduplicator: Deduplicator = field(default_factory=Deduplicator)
    reconnect_delay: float = 1.0
    max_delay: float = 30.0
    running: bool = False
    _ws: Optional[websockets.WebSocketClientProtocol] = None
    _session: Optional[aiohttp.ClientSession] = None
    _recv_latency: list[float] = field(default_factory=list)

    @classmethod
    def create(cls, ws_url: str, symbols: list[str]):
        return cls(ws_url=ws_url, symbols=symbols)

    async def connect(self):
        self.running = True
        self._session = aiohttp.ClientSession()
        # 20-level depth @ 100ms — enables real OBI/spread/depth_decay microstructure features
        streams = "/" + "/".join([f"{s.lower()}@depth20@100ms" for s in self.symbols])
        streams += "/" + "/".join([f"{s.lower()}@trade" for s in self.symbols])
        uri = f"{self.ws_url}/{streams}"
        delay = self.reconnect_delay

        while self.running:
            try:
                async with websockets.connect(uri, max_size=20 * 1024 * 1024) as ws:
                    self._ws = ws
                    delay = self.reconnect_delay
                    await self._receive_loop()
            except (ConnectionClosed, ConnectionClosedError):
                pass
            except asyncio.CancelledError:
                break
            except Exception:
                await asyncio.sleep(delay)
                delay = min(delay * 2, self.max_delay)

    async def _receive_loop(self):
        if not self._ws:
            return
        while self.running:
            try:
                msg = await asyncio.wait_for(self._ws.recv(), timeout=1.0)
                recv_ts = time.time()
                try:
                    data = json.loads(msg)
                    await self._process_message(data, recv_ts)
                except json.JSONDecodeError:
                    pass
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break

    async def _process_message(self, data: dict, recv_ts: float):
        event_type = data.get("e", "")
        sym = data.get("s", "")

        if event_type == "bookTicker":
            tick = MarketTick(
                symbol=sym,
                timestamp=datetime.utcnow(),
                bid=float(data.get("b", 0)),
                ask=float(data.get("a", 0)),
                mid_price=(float(data.get("b", 0)) + float(data.get("a", 0))) / 2,
                update_id=int(data.get("u", 0)),
            )
            if self.on_tick:
                await self.on_tick(tick)

        elif event_type == "trade":
            trade_id = int(data.get("t", 0))
            if self.deduplicator.is_trade_duplicate(trade_id):
                return
            tick = MarketTick(
                symbol=sym,
                timestamp=datetime.utcnow(),
                bid=0.0,
                ask=0.0,
                mid_price=float(data.get("p", 0)),
                volume=float(data.get("q", 0)),
                trade_count=1,
                update_id=trade_id,
            )
            if self.on_tick:
                await self.on_tick(tick)

    async def disconnect(self):
        self.running = False
        if self._session:
            await self._session.close()


@dataclass
class OrderBookState:
    symbol: str
    bids: dict[float, float] = field(default_factory=dict)
    asks: dict[float, float] = field(default_factory=dict)
    last_update_id: int = 0
    last_sync: datetime = field(default_factory=datetime.utcnow)

    def apply_update(self, bids: list[list], asks: list[list], update_id: int) -> bool:
        if update_id <= self.last_update_id and self.last_update_id > 0:
            return False

        for price, qty in bids:
            p, q = float(price), float(qty)
            if q == 0:
                self.bids.pop(p, None)
            else:
                self.bids[p] = q

        for price, qty in asks:
            p, q = float(price), float(qty)
            if q == 0:
                self.asks.pop(p, None)
            else:
                self.asks[p] = q

        self.last_update_id = update_id
        self.last_sync = datetime.utcnow()
        return True

    def get_snapshot(self, depth: int = 20) -> OrderBookSnapshot:
        sorted_bids = sorted(self.bids.items(), reverse=True)[:depth]
        sorted_asks = sorted(self.asks.items())[:depth]
        return OrderBookSnapshot(
            symbol=self.symbol,
            timestamp=self.last_sync,
            bids=[OrderBookLevel(price=p, quantity=q) for p, q in sorted_bids],
            asks=[OrderBookLevel(price=p, quantity=q) for p, q in sorted_asks],
            update_id=self.last_update_id,
        )


@dataclass
class BinanceREST:
    base_url: str
    api_key: str = ""
    api_secret: str = ""
    _session: Optional[aiohttp.ClientSession] = None

    @classmethod
    def create(cls, base_url: str, api_key: str = "", api_secret: str = ""):
        return cls(base_url=base_url, api_key=api_key, api_secret=api_secret)

    async def _request(self, method: str, endpoint: str, **kwargs) -> dict:
        if not self._session:
            self._session = aiohttp.ClientSession()
        url = f"{self.base_url}/{endpoint}"
        headers = {"X-MBX-APIKEY": self.api_key} if self.api_key else {}
        try:
            async with self._session.request(method, url, headers=headers, **kwargs) as resp:
                if resp.status == 429:
                    raise Exception("Rate limited")
                return await resp.json()
        except Exception as e:
            return {"error": str(e)}

    async def place_order(
        self,
        symbol: str,
        side: str,
        type: str,
        quantity: str,
        price: Optional[str] = None,
    ) -> dict:
        params = {"symbol": symbol, "side": side, "type": type, "quantity": quantity}
        if price:
            params["price"] = price
        if type == "IOC":
            params["timeInForce"] = "IOC"
        return await self._request("POST", "order", params=params)

    async def cancel_order(self, symbol: str, order_id: str) -> dict:
        return await self._request("DELETE", "order", params={"symbol": symbol, "orderId": order_id})

    async def query_order(self, order_id: str, symbol: str = "") -> dict:
        return await self._request("GET", "order", params={"symbol": symbol, "orderId": order_id})

    async def account_info(self) -> dict:
        return await self._request("GET", "account")

    async def exchange_info(self) -> dict:
        return await self._request("GET", "exchangeInfo")

    async def get_klines(self, symbol: str, interval: str, start_time: int = 0, end_time: int = 0, limit: int = 1500) -> list:
        """Fetch historical klines (candlesticks) for backtesting."""
        params = {"symbol": symbol, "interval": interval, "limit": limit}
        if start_time > 0:
            params["startTime"] = start_time
        if end_time > 0:
            params["endTime"] = end_time
        result = await self._request("GET", "klines", params=params)
        if isinstance(result, dict) and "error" in result:
            return []
        return result

    async def get_agg_trades(self, symbol: str, start_time: int = 0, end_time: int = 0, limit: int = 1000) -> list:
        """Fetch aggregated trades for microstructure backtesting."""
        params = {"symbol": symbol, "limit": limit}
        if start_time > 0:
            params["startTime"] = start_time
        if end_time > 0:
            params["endTime"] = end_time
        result = await self._request("GET", "aggTrades", params=params)
        if isinstance(result, dict) and "error" in result:
            return []
        return result

    async def get_historical_book(self, symbol: str, limit: int = 20) -> dict:
        """Fetch current order book snapshot for initial state."""
        result = await self._request("GET", "depth", params={"symbol": symbol, "limit": limit})
        if isinstance(result, dict) and "error" in result:
            return {}
        return result

    async def close(self):
        if self._session:
            await self._session.close()


@dataclass
class MarketDataIngestion:
    ws: BinanceWebSocket
    rest: BinanceREST
    books: dict[str, OrderBookState] = field(default_factory=dict)
    live_prices: dict[str, LivePrice] = field(default_factory=dict)
    ticks: dict[str, MarketTick] = field(default_factory=dict)
    on_price_update: Any = None

    @classmethod
    def create(cls, symbols: list[str], ws_url: str, rest_url: str, api_key: str = "", api_secret: str = ""):
        ws = BinanceWebSocket.create(ws_url, symbols)
        rest = BinanceREST.create(rest_url, api_key, api_secret)
        books = {s: OrderBookState(symbol=s) for s in symbols}
        return cls(ws=ws, rest=rest, books=books)

    async def start(self):
        self.ws.on_tick = self._handle_tick
        self.ws.on_book = self._handle_book
        await self.ws.connect()

    async def _handle_tick(self, tick: MarketTick):
        self.ticks[tick.symbol] = tick
        self.live_prices[tick.symbol] = LivePrice(
            bid=tick.bid,
            ask=tick.ask,
            mid=tick.mid_price,
            timestamp=tick.timestamp,
        )
        if self.on_price_update:
            await self.on_price_update(tick)

    async def _handle_book(self, book: OrderBookSnapshot):
        self.books[book.symbol].apply_update(
            [[l.price, l.quantity] for l in book.bids],
            [[l.price, l.quantity] for l in book.asks],
            book.update_id,
        )

    async def get_book(self, symbol: str) -> OrderBookSnapshot:
        return self.books.get(symbol, OrderBookState(symbol=symbol)).get_snapshot()

    async def close(self):
        await self.ws.disconnect()
        await self.rest.close()


class BinanceFuturesREST:
    def __init__(self, base_url: str, api_key: str = "", api_secret: str = ""):
        self.base_url = base_url
        self.api_key = api_key
        self.api_secret = api_secret
        self._session: Optional[aiohttp.ClientSession] = None
        self._time_offset: int = 0

    @classmethod
    def create(cls, base_url: str, api_key: str = "", api_secret: str = ""):
        return cls(base_url=base_url, api_key=api_key, api_secret=api_secret)

    async def _signed_request(self, method: str, endpoint: str, params: dict = None) -> dict:
        if not self._session:
            self._session = aiohttp.ClientSession()
        p = dict(params) if params else {}
        if self.api_key and self.api_secret:
            sig = _sign_request(p, self.api_secret, self._time_offset)
            sorted_p = sorted(p.items())
            qs = "&".join(f"{k}={v}" for k, v in sorted_p)
            url = f"{self.base_url}/{endpoint}?{qs}&signature={sig}"
        else:
            url = f"{self.base_url}/{endpoint}"
        headers = {"X-MBX-APIKEY": self.api_key} if self.api_key else {}
        async with self._session.request(method, url, headers=headers) as resp:
            data = await resp.json()
            if resp.status == 401:
                raise BinanceAuthError(f"Invalid API key: {data}")
            if resp.status == 403:
                raise BinanceAuthError(f"Forbidden — check API key permissions: {data}")
            if resp.status == 429:
                raise BinanceRateLimitError(f"Rate limited: {data}")
            if resp.status >= 500:
                raise BinanceServerError(f"Exchange error {resp.status}: {data}")
            if isinstance(data, dict) and "code" in data and data["code"] < 0:
                raise BinanceAPIError(f"Error {data.get('code')}: {data.get('msg')}", code=data.get("code"))
            return data

    async def get_balance(self) -> list[dict]:
        return await self._signed_request("GET", "fapi/v2/balance")

    async def get_positions(self) -> list[dict]:
        return await self._signed_request("GET", "fapi/v2/positionRisk")

    async def set_leverage(self, symbol: str, leverage: int) -> dict:
        return await self._signed_request("POST", "fapi/v1/leverage", {
            "symbol": symbol,
            "leverage": leverage,
        })

    async def place_order(self, symbol: str, side: str, order_type: str,
                          quantity: float, price: Optional[float] = None,
                          reduce_only: bool = False, position_side: str = "BOTH",
                          time_in_force: str = "GTC", stop_price: Optional[float] = None,
                          client_order_id: Optional[str] = None) -> dict:
        params = {
            "symbol": symbol,
            "side": side,
            "type": order_type,
            "quantity": f"{quantity:.6f}".rstrip("0").rstrip("."),
            "reduceOnly": "true" if reduce_only else "false",
            "positionSide": position_side,
        }
        if price is not None:
            params["price"] = f"{price:.4f}"
        if order_type == "LIMIT":
            params["timeInForce"] = time_in_force
        if stop_price is not None:
            params["stopPrice"] = f"{stop_price:.4f}"
        if client_order_id:
            params["newClientOrderId"] = client_order_id
        return await self._signed_request("POST", "fapi/v1/order", params)

    async def cancel_order(self, symbol: str, order_id: str) -> dict:
        return await self._signed_request("DELETE", "fapi/v1/order", {
            "symbol": symbol, "orderId": order_id,
        })

    async def cancel_all_orders(self, symbol: str) -> dict:
        return await self._signed_request("DELETE", "fapi/v1/allOpenOrders", {
            "symbol": symbol,
        })

    async def get_exchange_info(self) -> dict:
        return await self._signed_request("GET", "fapi/v1/exchangeInfo")

    async def get_server_time(self) -> int:
        data = await self._signed_request("GET", "fapi/v1/time")
        server_ms = int(data.get("serverTime", 0))
        local_ms = int(_time.time() * 1000)
        self._time_offset = server_ms - local_ms
        return server_ms

    async def get_account_info(self) -> dict:
        return await self._signed_request("GET", "fapi/v2/account")

    async def close(self):
        if self._session:
            await self._session.close()
            self._session = None


class BinanceAuthError(Exception):
    def __init__(self, msg):
        super().__init__(f"AUTH ERROR: {msg}")


class BinanceRateLimitError(Exception):
    pass


class BinanceServerError(Exception):
    pass


class BinanceAPIError(Exception):
    def __init__(self, msg, code: int = -1):
        super().__init__(msg)
        self.code = code


class ListenKeyManager:
    rest: BinanceFuturesREST
    listen_key: Optional[str] = None
    refresh_task: Optional[asyncio.Task] = None
    _closed: bool = False

    def __init__(self, rest: BinanceFuturesREST):
        self.rest = rest

    async def start(self) -> str:
        if not self.rest.api_key:
            raise RuntimeError("API key required for user data stream")
        data = await self.rest._signed_request("POST", "fapi/v1/listenKey")
        self.listen_key = data["listenKey"]
        self.refresh_task = asyncio.create_task(self._refresh_loop())
        return self.listen_key

    async def _refresh_loop(self):
        while not self._closed:
            await asyncio.sleep(55 * 60)
            if self._closed:
                break
            try:
                await self.rest._signed_request("PUT", "fapi/v1/listenKey")
            except Exception as e:
                logger.error(f"ListenKey refresh failed: {e}")

    async def close(self):
        self._closed = True
        if self.refresh_task:
            self.refresh_task.cancel()
            try:
                await self.refresh_task
            except asyncio.CancelledError:
                pass
        if self.listen_key and self.rest.api_key:
            try:
                await self.rest._signed_request("DELETE", "fapi/v1/listenKey")
            except Exception:
                pass
        self.listen_key = None


class BinanceFuturesWebSocket:
    ws_url: str
    listen_key_manager: ListenKeyManager
    on_balance_update: Any = None
    on_position_update: Any = None
    on_order_update: Any = None
    on_connect: Any = None
    on_disconnect: Any = None
    running: bool = False
    _ws: Optional[websockets.WebSocketClientProtocol] = None

    def __init__(self, ws_url: str, listen_key_manager: ListenKeyManager):
        self.ws_url = ws_url
        self.listen_key_manager = listen_key_manager

    @classmethod
    def create(cls, ws_private_url: str, listen_key_manager: ListenKeyManager):
        ws_full_url = f"{ws_private_url}/{listen_key_manager.listen_key}"
        return cls(ws_url=ws_full_url, listen_key_manager=listen_key_manager)

    async def connect(self):
        self.running = True
        delay = 1.0
        while self.running:
            try:
                async with websockets.connect(self.ws_url, max_size=10 * 1024 * 1024, open_timeout=5) as ws:
                    self._ws = ws
                    delay = 1.0
                    if self.on_connect:
                        await self.on_connect()
                    await self._receive_loop()
                    if self.on_disconnect:
                        await self.on_disconnect()
            except (ConnectionClosed, ConnectionClosedError):
                pass
            except asyncio.CancelledError:
                break
            except Exception:
                await asyncio.sleep(delay)
                delay = min(delay * 2, 30.0)

    async def _receive_loop(self):
        if not self._ws:
            return
        while self.running:
            try:
                msg = await asyncio.wait_for(self._ws.recv(), timeout=1.0)
                data = json.loads(msg)
                await self._process_message(data)
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break

    async def _process_message(self, data: dict):
        event_type = data.get("e", "")
        if event_type == "ACCOUNT_UPDATE":
            account_data = data.get("a", {})
            for b in account_data.get("B", []):
                if self.on_balance_update:
                    delta = float(b.get("wb", 0)) - float(b.get("cw", 0))
                    await self.on_balance_update({
                        "asset": b.get("a"),
                        "delta": delta,
                        "wallet_balance": float(b.get("wb", 0)),
                    })
            for p in account_data.get("P", []):
                if self.on_position_update:
                    amt = float(p.get("pa", 0))
                    if abs(amt) > 0:
                        entry = float(p.get("ep", 0))
                        mark = float(p.get("mp", entry))
                        lev = float(p.get("leverage", 20))
                        await self.on_position_update({
                            "symbol": p.get("s"),
                            "side": "LONG" if amt > 0 else "SHORT",
                            "position_amt": amt,
                            "entry_price": entry,
                            "mark_price": mark,
                            "unrealized_pnl": float(p.get("up", 0)),
                            "margin": abs(amt) * entry / lev if lev > 0 else 0,
                            "leverage": int(lev),
                        })
        elif event_type == "ORDER_TRADE_UPDATE":
            if self.on_order_update:
                o = data.get("o", {})
                await self.on_order_update(o)

    async def disconnect(self):
        self.running = False
        if self._ws:
            await self._ws.close()


class BinanceFuturesMarketStream:
    symbols: list[str]
    ws_url: str
    books: dict[str, OrderBookState]
    on_tick: Any = None
    on_book: Any = None
    on_connect: Any = None
    on_disconnect: Any = None
    running: bool = False
    _ws: Optional[websockets.WebSocketClientProtocol] = None

    def __init__(self, ws_market_url: str, symbols: list[str]):
        self.ws_url = ws_market_url
        self.symbols = symbols
        self.books = {s: OrderBookState(symbol=s) for s in symbols}

    async def connect(self):
        self.running = True
        streams = "/".join(
            [f"{s.lower()}@depth20@100ms" for s in self.symbols]
            + [f"{s.lower()}@trade" for s in self.symbols]
        )
        uri = f"{self.ws_url}/stream?streams={streams}"
        delay = 1.0
        while self.running:
            try:
                async with websockets.connect(uri, max_size=20 * 1024 * 1024, open_timeout=5) as ws:
                    self._ws = ws
                    delay = 1.0
                    if self.on_connect:
                        await self.on_connect()
                    await self._receive_loop()
                    if self.on_disconnect:
                        await self.on_disconnect()
            except (ConnectionClosed, ConnectionClosedError):
                pass
            except asyncio.CancelledError:
                break
            except Exception:
                await asyncio.sleep(delay)
                delay = min(delay * 2, 30.0)

    async def _receive_loop(self):
        if not self._ws:
            return
        while self.running:
            try:
                msg = await asyncio.wait_for(self._ws.recv(), timeout=1.0)
                try:
                    data = json.loads(msg)
                    await self._process_message(data)
                except json.JSONDecodeError:
                    pass
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break

    async def _process_message(self, data: dict):
        stream = data.get("stream", "")
        inner = data.get("data", {})
        if not stream or not inner:
            return
        sym = inner.get("s", "").upper() if inner.get("s") else ""
        if not sym or sym not in self.symbols:
            return
        event = inner.get("e", "")
        if event == "depthUpdate":
            bids = [[float(p), float(q)] for p, q in inner.get("b", [])]
            asks = [[float(p), float(q)] for p, q in inner.get("a", [])]
            u = int(inner.get("u", 0))
            book = self.books.get(sym)
            if book:
                book.apply_update(bids, asks, u)
                if self.on_book:
                    await self.on_book(sym, book.get_snapshot())
        elif event == "trade":
            price = float(inner.get("p", 0))
            qty = float(inner.get("q", 0))
            tick = MarketTick(
                symbol=sym,
                timestamp=datetime.utcnow(),
                bid=price,
                ask=price,
                mid_price=price,
                volume=qty,
                trade_count=1,
                update_id=int(inner.get("t", 0)),
            )
            if self.on_tick:
                await self.on_tick(tick)

    async def get_book(self, symbol: str) -> OrderBookSnapshot:
        return self.books.get(symbol, OrderBookState(symbol=symbol)).get_snapshot()

    async def disconnect(self):
        self.running = False
        if self._ws:
            await self._ws.close()
