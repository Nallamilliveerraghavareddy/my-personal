"""Live Upstox v2 Order Execution Engine with Institutional Risk Guardrails."""

from __future__ import annotations

import json
import os
import time as _time
from datetime import datetime, time
from pathlib import Path
from typing import Any, Literal, Optional
import httpx
from pydantic import BaseModel, Field

from agent.upstox_client import UPSTOX_API_BASE


DEFAULT_LOT_SIZES: dict[str, int] = {
    "NIFTY50": 75,
    "BANKNIFTY": 30,
    "FINNIFTY": 65,
    "MIDCPNIFTY": 120,
    "SENSEX": 20,
    "BANKEX": 30,
}


class RiskConfig(BaseModel):
    """Strict institutional risk management limits for live trading."""

    max_risk_per_trade_pct: float = Field(default=1.5, ge=0.1, le=5.0)
    max_daily_loss: float = Field(default=5000.0, ge=100.0)
    max_open_positions: int = Field(default=3, ge=1, le=20)
    enforce_market_hours: bool = False


class TradeOrderRequest(BaseModel):
    """Validated live order request submitted from the UI or API."""

    index: str
    signal: Literal["BUY", "SELL"]
    option_strike: int
    option_type: Literal["CE", "PE"]
    option_entry: float
    option_sl: float
    option_target_1: float
    option_target_2: float
    instrument_key: Optional[str] = None
    trading_symbol: Optional[str] = None
    lot_size: Optional[int] = None
    lots: int = Field(default=1, ge=1, le=50)
    order_type: Literal["MARKET", "LIMIT"] = "MARKET"
    product: Literal["I", "D"] = "I"  # I = Intraday, D = Delivery
    place_sl_order: bool = True


class EquityOrderRequest(BaseModel):
    """Validated Equity Cash order with strict ₹10k Capital Protection guardrails."""

    symbol: str
    instrument_key: str
    signal: Literal["BUY", "SELL"]
    quantity: int = Field(ge=1, le=500)
    entry_price: float = Field(gt=0)
    stop_loss: float = Field(gt=0)
    target_1: float = Field(gt=0)
    target_2: Optional[float] = None
    capital_limit: float = Field(default=10000.0, ge=1000.0, le=50000.0)
    max_risk_pct: float = Field(default=2.0, ge=0.5, le=2.0)
    max_trades_per_day: int = Field(default=2, ge=1, le=3)
    order_type: Literal["MARKET", "LIMIT"] = "MARKET"
    product: Literal["I", "D"] = "I"
    place_sl_order: bool = True


class TradeAuditStore:
    """Persists live execution audit logs in local JSON."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.audit_path = data_dir / "trade_audit.json"

    def _read_json(self, path: Path, default: Any) -> Any:
        if not path.exists():
            return default
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return default

    def _write_json(self, path: Path, data: Any) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(tmp_path, path)

    def append_audit(self, entry: dict[str, Any]) -> None:
        logs = self._read_json(self.audit_path, [])
        logs.insert(0, entry)
        self._write_json(self.audit_path, logs[:200])

    def get_audit(self) -> list[dict[str, Any]]:
        return self._read_json(self.audit_path, [])


class UpstoxTradingEngine:
    """Executes and manages live Upstox v2 option orders with strict risk gates."""

    def __init__(self, data_dir: Path, access_token: str = "", risk: Optional[RiskConfig] = None) -> None:
        self.store = TradeAuditStore(data_dir)
        self.access_token = access_token.strip()
        self.risk = risk or RiskConfig()
        self.headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.access_token}",
        }

    def _request(self, method: str, path: str, payload: Optional[dict[str, Any]] = None) -> Any:
        if not self.access_token:
            raise PermissionError("Upstox Access Token is missing. Connect Live OAuth in Settings.")
        url = f"{UPSTOX_API_BASE}{path}"
        # Retry transient network/5xx errors ONLY on idempotent GETs (never duplicate live POST orders)
        max_attempts = 3 if method.upper() == "GET" else 1
        resp = None
        for attempt in range(max_attempts):
            try:
                with httpx.Client(timeout=20.0, headers=self.headers) as client:
                    resp = client.request(method, url, json=payload)
                if resp.status_code in (429, 502, 503, 504) and attempt < max_attempts - 1:
                    _time.sleep(0.5 * (2 ** attempt))
                    continue
                break
            except (httpx.TimeoutException, httpx.ConnectError) as exc:
                if attempt < max_attempts - 1:
                    _time.sleep(0.4 * (2 ** attempt))
                    continue
                raise RuntimeError(f"Upstox network error: {exc}") from exc
        assert resp is not None
        if resp.status_code == 401:
            raise PermissionError(
                "Upstox returned 401 Unauthorized. Live orders and portfolio require a daily OAuth trading token "
                "(not a read-only Analytics token). Open Upstox Settings and click 'Connect Live OAuth'."
            )
        if resp.status_code >= 400:
            try:
                err_body = resp.json()
                msg = err_body.get("errors") or err_body.get("message") or resp.text
            except Exception:
                msg = resp.text
            raise RuntimeError(f"Upstox Order API error ({resp.status_code}): {msg}")
        data = resp.json()
        if data.get("status") != "success":
            raise RuntimeError(f"Upstox API error: {data.get('errors') or data}")
        return data.get("data")

    @staticmethod
    def is_nse_market_open(now: Optional[datetime] = None) -> bool:
        dt = now or datetime.now()
        if dt.weekday() >= 5:
            return False
        t = dt.time()
        return time(9, 15) <= t <= time(15, 25)

    def get_funds(self) -> dict[str, Any]:
        data = self._request("GET", "/user/get-funds-and-margin")
        eq = (data or {}).get("equity") or {}
        return {
            "mode": "live",
            "available_margin": float(eq.get("available_margin") or 0.0),
            "used_margin": float(eq.get("used_margin") or 0.0),
            "payin_amount": float(eq.get("payin_amount") or 0.0),
            "raw": eq,
        }

    def get_positions(self) -> list[dict[str, Any]]:
        data = self._request("GET", "/portfolio/short-term-positions")
        return data if isinstance(data, list) else []

    def get_orders(self) -> list[dict[str, Any]]:
        data = self._request("GET", "/order/retrieve-all")
        return data if isinstance(data, list) else []

    def _validate_risk_gates(self, req: TradeOrderRequest) -> None:
        if self.risk.enforce_market_hours and not self.is_nse_market_open():
            raise ValueError("NSE market is currently closed (09:15–15:25 IST). Order blocked by market-hours guard.")
        if req.option_sl >= req.option_entry:
            raise ValueError("Invalid Stop-Loss: option SL must be strictly below option entry price.")
        if req.option_target_1 <= req.option_entry:
            raise ValueError("Invalid Target: option Target 1 must be above option entry price.")
        if not req.instrument_key:
            raise ValueError(
                "Missing Upstox option instrument_key. Scan using 'Upstox Live API v2' with Option Chain enabled "
                "so the exact NSE_FO contract key is resolved before placing a live order."
            )

    def execute_trade(self, req: TradeOrderRequest) -> dict[str, Any]:
        """Place a live Upstox v2 BUY option order (CE for BUY, PE for SELL) with optional paired SL."""
        self._validate_risk_gates(req)
        lot_size = req.lot_size or DEFAULT_LOT_SIZES.get(req.index.upper(), 75)
        quantity = lot_size * req.lots
        symbol = req.trading_symbol or f"{req.index.upper()} {req.option_strike} {req.option_type}"
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        entry_payload = {
            "quantity": quantity,
            "product": req.product,
            "validity": "DAY",
            "price": req.option_entry if req.order_type == "LIMIT" else 0.0,
            "tag": "stock_agent_entry",
            "instrument_token": req.instrument_key,
            "order_type": req.order_type,
            "transaction_type": "BUY",
            "disclosed_quantity": 0,
            "trigger_price": 0.0,
            "is_amo": False,
        }
        entry_res = self._request("POST", "/order/place", payload=entry_payload)
        order_id = (entry_res or {}).get("order_id")

        sl_order_id = None
        sl_warning = None
        if req.place_sl_order and order_id:
            try:
                sl_limit = round(max(0.5, req.option_sl - 1.0), 2)
                sl_payload = {
                    "quantity": quantity,
                    "product": req.product,
                    "validity": "DAY",
                    "price": sl_limit,
                    "tag": "stock_agent_sl",
                    "instrument_token": req.instrument_key,
                    "order_type": "SL",
                    "transaction_type": "SELL",
                    "disclosed_quantity": 0,
                    "trigger_price": req.option_sl,
                    "is_amo": False,
                }
                sl_res = self._request("POST", "/order/place", payload=sl_payload)
                sl_order_id = (sl_res or {}).get("order_id")
            except Exception as exc:
                sl_warning = f"Entry filled ({order_id}) but protective SL order failed: {exc}"

        audit = {
            "order_id": order_id,
            "sl_order_id": sl_order_id,
            "timestamp": ts,
            "mode": "live",
            "index": req.index,
            "trading_symbol": symbol,
            "instrument_key": req.instrument_key,
            "quantity": quantity,
            "entry_price": req.option_entry,
            "stop_loss": req.option_sl,
            "target_1": req.option_target_1,
            "target_2": req.option_target_2,
            "sl_warning": sl_warning,
        }
        self.store.append_audit(audit)
        return {"executed": True, **audit}

    def get_today_equity_trade_count(self) -> int:
        """Count today's executed Capital Protection equity orders for the daily trade lock."""
        today_prefix = datetime.now().strftime("%Y-%m-%d")
        logs = self.store.get_audit()
        return sum(
            1
            for entry in logs
            if entry.get("trade_type") == "equity_safe"
            and str(entry.get("timestamp", "")).startswith(today_prefix)
        )

    def _validate_equity_guardrails(self, req: EquityOrderRequest) -> None:
        if self.risk.enforce_market_hours and not self.is_nse_market_open():
            raise ValueError("NSE market is currently closed (09:15–15:25 IST). Order blocked by market-hours guard.")
        today_count = self.get_today_equity_trade_count()
        if today_count >= req.max_trades_per_day:
            raise ValueError(
                f"Daily trade lock active: {today_count}/{req.max_trades_per_day} Capital Protection trades already executed today. "
                "Step away and protect your capital until the next session."
            )
        if not req.instrument_key or not (req.instrument_key.startswith("NSE_EQ|") or req.instrument_key.startswith("BSE_EQ|")):
            raise ValueError("Capital Protection mode only permits NSE_EQ/BSE_EQ Cash equity orders (no F&O derivatives).")
        if req.signal == "BUY":
            if req.stop_loss >= req.entry_price:
                raise ValueError("Invalid Stop-Loss: for a BUY order, SL must be strictly below entry price.")
            if req.target_1 <= req.entry_price:
                raise ValueError("Invalid Target: for a BUY order, Target 1 must be above entry price.")
        else:
            if req.stop_loss <= req.entry_price:
                raise ValueError("Invalid Stop-Loss: for a SELL order, SL must be strictly above entry price.")
            if req.target_1 >= req.entry_price:
                raise ValueError("Invalid Target: for a SELL order, Target 1 must be below entry price.")

        capital_used = req.quantity * req.entry_price
        if capital_used > req.capital_limit + 1e-6:
            raise ValueError(
                f"Capital cap exceeded: {req.quantity} × ₹{req.entry_price:.2f} = ₹{capital_used:.2f} > ₹{req.capital_limit:.2f} limit."
            )
        risk_per_share = abs(req.entry_price - req.stop_loss)
        total_risk = req.quantity * risk_per_share
        max_risk_rs = req.capital_limit * (req.max_risk_pct / 100.0)
        if total_risk > max_risk_rs + 1e-6:
            raise ValueError(
                f"Risk cap exceeded: ₹{total_risk:.2f} risk at SL exceeds {req.max_risk_pct:.1f}% limit (₹{max_risk_rs:.2f}). Reduce quantity."
            )

    def execute_equity_trade(self, req: EquityOrderRequest) -> dict[str, Any]:
        """Execute a strictly risk-capped NSE_EQ Cash order with optional paired SL."""
        self._validate_equity_guardrails(req)
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        entry_payload = {
            "quantity": req.quantity,
            "product": req.product,
            "validity": "DAY",
            "price": round(req.entry_price, 2) if req.order_type == "LIMIT" else 0.0,
            "tag": "cap_protect_entry",
            "instrument_token": req.instrument_key,
            "order_type": req.order_type,
            "transaction_type": req.signal,
            "disclosed_quantity": 0,
            "trigger_price": 0.0,
            "is_amo": False,
        }
        entry_res = self._request("POST", "/order/place", payload=entry_payload)
        order_id = (entry_res or {}).get("order_id")

        sl_order_id = None
        sl_warning = None
        if req.place_sl_order and order_id:
            try:
                sl_tx = "SELL" if req.signal == "BUY" else "BUY"
                sl_buffer = max(0.5, round(req.stop_loss * 0.002, 2))
                sl_limit = round(max(0.05, req.stop_loss - sl_buffer), 2) if sl_tx == "SELL" else round(req.stop_loss + sl_buffer, 2)
                sl_payload = {
                    "quantity": req.quantity,
                    "product": req.product,
                    "validity": "DAY",
                    "price": sl_limit,
                    "tag": "cap_protect_sl",
                    "instrument_token": req.instrument_key,
                    "order_type": "SL",
                    "transaction_type": sl_tx,
                    "disclosed_quantity": 0,
                    "trigger_price": round(req.stop_loss, 2),
                    "is_amo": False,
                }
                sl_res = self._request("POST", "/order/place", payload=sl_payload)
                sl_order_id = (sl_res or {}).get("order_id")
            except Exception as exc:
                sl_warning = f"Entry filled ({order_id}) but protective SL order failed: {exc}"

        capital_used = round(req.quantity * req.entry_price, 2)
        actual_risk = round(req.quantity * abs(req.entry_price - req.stop_loss), 2)
        audit = {
            "order_id": order_id,
            "sl_order_id": sl_order_id,
            "timestamp": ts,
            "mode": "live",
            "trade_type": "equity_safe",
            "index": req.symbol.upper(),
            "trading_symbol": f"{req.symbol.upper()} EQ",
            "instrument_key": req.instrument_key,
            "signal": req.signal,
            "quantity": req.quantity,
            "entry_price": req.entry_price,
            "stop_loss": req.stop_loss,
            "target_1": req.target_1,
            "target_2": req.target_2,
            "capital_used": capital_used,
            "actual_risk_rs": actual_risk,
            "sl_warning": sl_warning,
        }
        self.store.append_audit(audit)
        return {
            "executed": True,
            "today_trades": self.get_today_equity_trade_count(),
            "max_trades_per_day": req.max_trades_per_day,
            **audit,
        }

    def close_position(
        self,
        instrument_key: str,
        quantity: int,
        product: str = "I",
    ) -> dict[str, Any]:
        """Square off an open live Upstox position with a MARKET order."""
        if not instrument_key or not quantity:
            raise ValueError("instrument_key and non-zero quantity are required to square off a live Upstox position.")
        tx_type = "SELL" if quantity > 0 else "BUY"
        payload = {
            "quantity": abs(quantity),
            "product": product,
            "validity": "DAY",
            "price": 0.0,
            "tag": "stock_agent_exit",
            "instrument_token": instrument_key,
            "order_type": "MARKET",
            "transaction_type": tx_type,
            "disclosed_quantity": 0,
            "trigger_price": 0.0,
            "is_amo": False,
        }
        res = self._request("POST", "/order/place", payload=payload)
        return {"closed": True, "mode": "live", "order_id": (res or {}).get("order_id")}
