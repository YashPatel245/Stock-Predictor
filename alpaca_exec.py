"""Alpaca Markets order helpers (paper by default)."""

from __future__ import annotations

import os
from typing import Literal

from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest


def read_alpaca_keys() -> tuple[str, str]:
    key = (
        os.environ.get("ALPACA_API_KEY")
        or os.environ.get("APCA_API_KEY_ID")
        or ""
    ).strip()
    secret = (
        os.environ.get("ALPACA_SECRET_KEY")
        or os.environ.get("APCA_API_SECRET_KEY")
        or ""
    ).strip()
    return key, secret


def make_client(*, paper: bool) -> TradingClient:
    key, secret = read_alpaca_keys()
    if not key or not secret:
        raise RuntimeError(
            "Missing Alpaca credentials. Set ALPACA_API_KEY and ALPACA_SECRET_KEY "
            "(or APCA_API_KEY_ID and APCA_API_SECRET_KEY)."
        )
    return TradingClient(key, secret, paper=paper)


def submit_market_order(
    client: TradingClient,
    symbol: str,
    side: Literal["buy", "sell"],
    qty: int,
) -> str:
    if qty < 1:
        raise ValueError("qty must be at least 1")
    order_side = OrderSide.BUY if side == "buy" else OrderSide.SELL
    req = MarketOrderRequest(
        symbol=symbol.upper(),
        qty=qty,
        side=order_side,
        time_in_force=TimeInForce.DAY,
    )
    order = client.submit_order(order_data=req)
    return str(order.id)
