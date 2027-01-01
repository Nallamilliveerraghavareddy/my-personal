"""Multi-Asset Confluence Trading Signal Bot (India Equities/Index + Commodities + US Stocks).

- Indian Index & NSE Equities: Primary Upstox API v3 (with Yahoo Finance fallback), NSE hours (09:15-15:15 IST)
- Commodities (Gold, Silver, Crude Oil): Yahoo Finance futures, MCX/Global hours (09:00-23:30 IST)
- US Stocks (AAPL, NVDA, TSLA, MSFT, QQQ): Yahoo Finance, NYSE/NASDAQ hours (09:30-16:00 America/New_York)
- Runs every 1 minute via --loop-minutes 5 inside a 5-minute GitHub Actions cron (or standalone loop).
- Zero-repainting closed-candle evaluation, EMA 21/50/200 + RSI(14) + ADX(14) > 25 + ATR(14) SL/TP1/TP2.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import sys
import time
import urllib.parse
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

try:
    import pandas_ta as ta
except Exception:
    ta = None

# =============================================================================
# User Configuration — Add/Remove Symbols Here
# =============================================================================
INTERVAL = os.getenv("BOT_INTERVAL", "5m").strip()  # "1m", "3m", "5m", "15m", "30m", "1h"

WATCHLIST: list[dict[str, str]] = [
    # --- Indian Index & NSE Equities (Upstox v3 primary, Yahoo fallback) ---
    {"name": "NIFTY 50", "market": "IN_EQUITY", "currency": "₹", "upstox_key": "NSE_INDEX|Nifty 50", "yf_ticker": "^NSEI"},
    {"name": "RELIANCE", "market": "IN_EQUITY", "currency": "₹", "upstox_key": "NSE_EQ|INE002A01018", "yf_ticker": "RELIANCE.NS"},
    {"name": "HDFCBANK", "market": "IN_EQUITY", "currency": "₹", "upstox_key": "NSE_EQ|INE040A01034", "yf_ticker": "HDFCBANK.NS"},
    {"name": "ICICIBANK", "market": "IN_EQUITY", "currency": "₹", "upstox_key": "NSE_EQ|INE090A01021", "yf_ticker": "ICICIBANK.NS"},
    {"name": "TCS", "market": "IN_EQUITY", "currency": "₹", "upstox_key": "NSE_EQ|INE467B01029", "yf_ticker": "TCS.NS"},
    # --- Commodities (Global Futures aligned with MCX hours) ---
    {"name": "GOLD", "market": "COMMODITY", "currency": "$", "upstox_key": "", "yf_ticker": "GC=F"},
    {"name": "SILVER", "market": "COMMODITY", "currency": "$", "upstox_key": "", "yf_ticker": "SI=F"},
    {"name": "CRUDE OIL", "market": "COMMODITY", "currency": "$", "upstox_key": "", "yf_ticker": "CL=F"},
    # --- US Equities & ETF (NYSE / NASDAQ hours) ---
    {"name": "AAPL", "market": "US_EQUITY", "currency": "$", "upstox_key": "", "yf_ticker": "AAPL"},
    {"name": "NVDA", "market": "US_EQUITY", "currency": "$", "upstox_key": "", "yf_ticker": "NVDA"},
    {"name": "TSLA", "market": "US_EQUITY", "currency": "$", "upstox_key": "", "yf_ticker": "TSLA"},
    {"name": "MSFT", "market": "US_EQUITY", "currency": "$", "upstox_key": "", "yf_ticker": "MSFT"},
    {"name": "QQQ (NASDAQ)", "market": "US_EQUITY", "currency": "$", "upstox_key": "", "yf_ticker": "QQQ"},
]

INTERVAL_MAP: dict[str, tuple[str, int, int]] = {
    "1m": ("minutes", 1, 60),
    "3m": ("minutes", 3, 180),
    "5m": ("minutes", 5, 300),
    "15m": ("minutes", 15, 900),
    "30m": ("minutes", 30, 1800),
    "1h": ("hours", 1, 3600),
}

EMA_FAST = 21
EMA_SLOW = 50
EMA_TREND = 200
RSI_LEN = 14
ADX_LEN = 14
ATR_LEN = 14

ADX_MIN = 25.0
ATR_SL_MULT = 1.5
RR_TP1 = 1.5
RR_TP2 = 2.5

STATE_FILE = Path(__file__).resolve().parent / "last_signals.json"
IST = ZoneInfo("Asia/Kolkata")
US_EASTERN = ZoneInfo("America/New_York")
UPSTOX_BASE = "https://api.upstox.com"


def load_local_env() -> None:
    """Load local .env when running on your Mac/server (GitHub Actions injects Secrets via env)."""
    env_path = Path(__file__).resolve().parent / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        val = val.strip().strip('"').strip("'")
        if val:
            os.environ.setdefault(key.strip(), val)


# =============================================================================
# Per-Market Trading Hours & Per-Asset State Persistence
# =============================================================================
def is_market_open(market: str, now_utc: datetime | None = None) -> bool:
    """Check whether the given market (IN_EQUITY, COMMODITY, US_EQUITY) is currently open."""
    now = now_utc or datetime.now(IST)
    if market == "IN_EQUITY":
        dt = now.astimezone(IST)
        return dt.weekday() < 5 and 915 <= (dt.hour * 100 + dt.minute) <= 1515
    if market == "COMMODITY":
        dt = now.astimezone(IST)
        return dt.weekday() < 5 and 900 <= (dt.hour * 100 + dt.minute) <= 2330
    if market == "US_EQUITY":
        dt = now.astimezone(US_EASTERN)
        return dt.weekday() < 5 and 930 <= (dt.hour * 100 + dt.minute) <= 1600
    return False


def load_signal_state() -> dict[str, str]:
    if not STATE_FILE.exists():
        return {}
    try:
        data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_signal_state(state: dict[str, str]) -> None:
    STATE_FILE.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")


# =============================================================================
# Market Data Fetching (Upstox API v3 for India + Yahoo Finance for Global)
# =============================================================================
def fetch_ohlcv_upstox(instrument_key: str, interval: str) -> pd.DataFrame:
    token = os.getenv("UPSTOX_ACCESS_TOKEN", "").strip()
    if not token:
        raise RuntimeError("UPSTOX_ACCESS_TOKEN is not set.")
    if interval not in INTERVAL_MAP:
        raise ValueError(f"Unsupported interval '{interval}'.")

    unit, num, bar_seconds = INTERVAL_MAP[interval]
    enc_key = urllib.parse.quote(instrument_key, safe="")
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}

    lookback_days = 10 if interval == "1m" else 35 if interval in ("15m", "30m", "1h") else 25
    today = datetime.now(IST).date()
    start_date = today - timedelta(days=lookback_days)
    end_date = today - timedelta(days=1)

    raw_rows: list[list] = []
    for url in (
        f"{UPSTOX_BASE}/v3/historical-candle/{enc_key}/{unit}/{num}/{end_date}/{start_date}",
        f"{UPSTOX_BASE}/v3/historical-candle/intraday/{enc_key}/{unit}/{num}",
    ):
        resp = requests.get(url, headers=headers, timeout=20)
        resp.raise_for_status()
        payload = resp.json()
        if payload.get("status") != "success":
            raise RuntimeError(f"Upstox API error: {payload}")
        raw_rows.extend((payload.get("data") or {}).get("candles") or [])

    if not raw_rows:
        raise RuntimeError(f"Upstox returned no candles for {instrument_key} ({interval}).")

    now_ist = datetime.now(IST)
    records: list[dict] = []
    for row in raw_rows:
        ts = pd.Timestamp(row[0]).tz_convert(IST)
        if ts.to_pydatetime() + timedelta(seconds=bar_seconds + 5) > now_ist:
            continue  # Exclude forming candle
        records.append(
            {
                "ts": ts,
                "open": float(row[1]),
                "high": float(row[2]),
                "low": float(row[3]),
                "close": float(row[4]),
                "volume": float(row[5]),
            }
        )

    if not records:
        raise RuntimeError(f"No closed Upstox candles for {instrument_key}.")
    return pd.DataFrame(records).drop_duplicates(subset=["ts"]).set_index("ts").sort_index()


def fetch_ohlcv_yfinance(ticker: str, interval: str) -> pd.DataFrame:
    # Yahoo Finance limits: 1m -> max 7d, 5m/15m/30m -> up to 60d
    yf_interval = "1m" if interval == "3m" else interval
    period = "5d" if yf_interval == "1m" else "15d" if yf_interval == "5m" else "30d"
    df = yf.download(ticker, interval=yf_interval, period=period, progress=False, auto_adjust=False)
    if df is None or df.empty:
        raise RuntimeError(f"No Yahoo Finance data for {ticker} ({yf_interval}).")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] for col in df.columns]
    df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna()
    df.index = df.index.tz_localize("UTC").tz_convert(IST) if df.index.tz is None else df.index.tz_convert(IST)
    if interval == "3m":
        df = df.resample("3min").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    return df.iloc[:-1] if len(df) > 1 else df  # Drop forming bar


def fetch_asset_ohlcv(asset: dict[str, str]) -> tuple[pd.DataFrame, str]:
    upstox_key = asset.get("upstox_key", "").strip()
    if upstox_key and os.getenv("UPSTOX_ACCESS_TOKEN", "").strip():
        try:
            return fetch_ohlcv_upstox(upstox_key, INTERVAL), "Upstox Live v3"
        except Exception as exc:
            print(f"[{asset['name']}] Upstox fallback to Yahoo Finance: {exc}")
    return fetch_ohlcv_yfinance(asset["yf_ticker"], INTERVAL), "Yahoo Finance"


# =============================================================================
# Indicator Computation & Confluence Strategy
# =============================================================================
def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    if ta is not None:
        data["ema21"] = ta.ema(data["close"], length=EMA_FAST)
        data["ema50"] = ta.ema(data["close"], length=EMA_SLOW)
        data["ema200"] = ta.ema(data["close"], length=EMA_TREND)
        data["rsi"] = ta.rsi(data["close"], length=RSI_LEN)
        data["atr"] = ta.atr(data["high"], data["low"], data["close"], length=ATR_LEN)
        adx_df = ta.adx(data["high"], data["low"], data["close"], length=ADX_LEN)
        adx_col = f"ADX_{ADX_LEN}"
        data["adx"] = adx_df[adx_col] if adx_df is not None and adx_col in adx_df.columns else np.nan
    else:
        data["ema21"] = data["close"].ewm(span=EMA_FAST, adjust=False).mean()
        data["ema50"] = data["close"].ewm(span=EMA_SLOW, adjust=False).mean()
        data["ema200"] = data["close"].ewm(span=EMA_TREND, adjust=False).mean()

        delta = data["close"].diff()
        gain = delta.clip(lower=0.0).ewm(alpha=1 / RSI_LEN, adjust=False).mean()
        loss = (-delta.clip(upper=0.0)).ewm(alpha=1 / RSI_LEN, adjust=False).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi = 100.0 - (100.0 / (1.0 + rs))
        data["rsi"] = rsi.where(loss != 0, np.where(gain > 0, 100.0, 50.0)).fillna(50.0)

        prev_close = data["close"].shift(1)
        tr = pd.concat(
            [data["high"] - data["low"], (data["high"] - prev_close).abs(), (data["low"] - prev_close).abs()],
            axis=1,
        ).max(axis=1)
        data["atr"] = tr.ewm(alpha=1 / ATR_LEN, adjust=False).mean()

        up_move, down_move = data["high"].diff(), -data["low"].diff()
        plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
        minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
        atr_smooth = tr.ewm(alpha=1 / ADX_LEN, adjust=False).mean().replace(0, np.nan)
        plus_di = 100.0 * pd.Series(plus_dm, index=data.index).ewm(alpha=1 / ADX_LEN, adjust=False).mean() / atr_smooth
        minus_di = 100.0 * pd.Series(minus_dm, index=data.index).ewm(alpha=1 / ADX_LEN, adjust=False).mean() / atr_smooth
        dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
        data["adx"] = dx.ewm(alpha=1 / ADX_LEN, adjust=False).mean()

    return data.dropna(subset=["ema21", "ema50", "ema200", "rsi", "atr", "adx"])


def evaluate_closed_candle(asset: dict[str, str], df: pd.DataFrame, data_source: str) -> dict | None:
    if len(df) < 2:
        return None

    bar = df.iloc[-1]  # Strictly last CLOSED candle (forming bar excluded during fetch)
    bar_ts = df.index[-1]
    close, ema21, ema50, ema200 = float(bar["close"]), float(bar["ema21"]), float(bar["ema50"]), float(bar["ema200"])
    rsi, adx, atr = float(bar["rsi"]), float(bar["adx"]), float(bar["atr"])

    print(
        f"[{asset['market']} | {asset['name']} | {data_source}] "
        f"{bar_ts.strftime('%H:%M IST')} Close={close:.2f} RSI={rsi:.1f} ADX={adx:.1f} ATR={atr:.2f}"
    )

    if adx <= ADX_MIN or atr <= 0:
        return None

    if close > ema200 and ema21 > ema50 and (55.0 < rsi < 70.0):
        signal_type, direction = "BUY", 1
    elif close < ema200 and ema21 < ema50 and (30.0 < rsi < 45.0):
        signal_type, direction = "SELL", -1
    else:
        return None

    risk = ATR_SL_MULT * atr
    sl = close - direction * risk
    tp1 = close + direction * risk * RR_TP1
    tp2 = close + direction * risk * RR_TP2
    risk_pct = (risk / close) * 100.0 if close > 0 else 0.0

    return {
        "name": asset["name"],
        "market": asset["market"],
        "currency": asset["currency"],
        "instrument": asset["upstox_key"] if data_source.startswith("Upstox") else asset["yf_ticker"],
        "data_source": data_source,
        "interval": INTERVAL,
        "signal": signal_type,
        "entry": round(close, 2),
        "sl": round(sl, 2),
        "tp1": round(tp1, 2),
        "tp2": round(tp2, 2),
        "risk_pct": round(risk_pct, 2),
        "rr_tp1": RR_TP1,
        "rr_tp2": RR_TP2,
        "rsi": round(rsi, 1),
        "adx": round(adx, 1),
        "atr": round(atr, 2),
        "timestamp_ist": bar_ts.strftime("%Y-%m-%d %H:%M IST"),
        "signature": f"{bar_ts.isoformat()}|{asset['name']}|{INTERVAL}|{signal_type}",
    }


# =============================================================================
# Telegram Alert Formatting & Delivery
# =============================================================================
MARKET_LABELS = {
    "IN_EQUITY": "🇮🇳 Indian Equity / Index",
    "COMMODITY": "🛢️ Commodity Futures",
    "US_EQUITY": "🇺🇸 US Equity / ETF",
}


def format_telegram_html(sig: dict) -> str:
    icon = "🟢" if sig["signal"] == "BUY" else "🔴"
    cur = html.escape(sig["currency"])
    mkt = MARKET_LABELS.get(sig["market"], sig["market"])
    return (
        f"🚨 <b>{icon} {sig['signal']} SIGNAL — {html.escape(sig['name'])}</b> 🚨\n"
        f"🏷️ <b>Market:</b> {mkt}\n"
        f"📡 <b>Feed:</b> {html.escape(sig['data_source'])} ({html.escape(sig['instrument'])})\n"
        f"⏱ <b>Timeframe:</b> {html.escape(sig['interval'])} (Closed Bar) | 🕒 {html.escape(sig['timestamp_ist'])}\n\n"
        f"🎯 <b>Trade Levels (ATR-Based):</b>\n"
        f"• <b>Entry Price:</b> {cur}{sig['entry']:.2f}\n"
        f"• <b>Stop-Loss:</b> {cur}{sig['sl']:.2f} <i>(1.5× ATR | Risk: {sig['risk_pct']:.2f}%)</i>\n"
        f"• <b>Target 1:</b> {cur}{sig['tp1']:.2f} <i>(R:R 1:{sig['rr_tp1']})</i>\n"
        f"• <b>Target 2:</b> {cur}{sig['tp2']:.2f} <i>(R:R 1:{sig['rr_tp2']})</i>\n\n"
        f"📊 <b>Confluence Confirmation:</b>\n"
        f"• <b>Trend:</b> Price vs EMA200 &amp; EMA21/EMA50 aligned\n"
        f"• <b>Momentum &amp; Strength:</b> RSI(14) = {sig['rsi']} | ADX(14) = {sig['adx']} | ATR(14) = {sig['atr']}\n\n"
        f"⚠️ <i>For educational &amp; research purposes only. Not SEBI/SEC-registered investment advice.</i>"
    )


def format_test_telegram_html(asset: dict[str, str], df: pd.DataFrame, data_source: str) -> str:
    bar = df.iloc[-1]
    bar_ts = df.index[-1]
    close, atr, rsi, adx = float(bar["close"]), float(bar["atr"]), float(bar["rsi"]), float(bar["adx"])
    risk = ATR_SL_MULT * atr
    cur = html.escape(asset["currency"])
    risk_pct = (risk / close) * 100.0 if close > 0 else 0.0
    return (
        f"🧪 <b>TEST CALL — {html.escape(asset['name'])} (Multi-Market Bot Verified)</b> 🧪\n"
        f"📡 <b>Feed:</b> {html.escape(data_source)} | ⏱ <b>TF:</b> {html.escape(INTERVAL)} | 🕒 {html.escape(bar_ts.strftime('%Y-%m-%d %H:%M IST'))}\n"
        f"🌐 <b>Active Watchlist:</b> {len(WATCHLIST)} symbols (India Equities, Commodities, US Stocks)\n\n"
        f"🎯 <b>Sample ATR Levels:</b>\n"
        f"• <b>Close:</b> {cur}{close:.2f} | <b>SL:</b> {cur}{close - risk:.2f} ({risk_pct:.2f}%)\n"
        f"• <b>TP1:</b> {cur}{close + risk * RR_TP1:.2f} | <b>TP2:</b> {cur}{close + risk * RR_TP2:.2f}\n"
        f"📊 <b>Indicators:</b> RSI(14)={rsi:.1f} | ADX(14)={adx:.1f} | ATR(14)={atr:.2f}\n"
        f"⚠️ <i>Test message only — NOT a live trade signal.</i>"
    )


def send_telegram_alert(message_html: str) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        raise RuntimeError("Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID environment variable.")

    resp = requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        json={
            "chat_id": chat_id,
            "text": message_html,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        },
        timeout=15,
    )
    resp.raise_for_status()
    data = resp.json()
    if not data.get("ok"):
        raise RuntimeError(f"Telegram API error: {data}")


def scan_once(state: dict[str, str], ignore_hours: bool = False) -> bool:
    """Scan all currently open markets once. Return True if any new signal was sent."""
    changed = False
    active_assets = [a for a in WATCHLIST if ignore_hours or is_market_open(a["market"])]
    if not active_assets:
        print("All markets (India, Commodities, US) are currently closed.")
        return False

    for asset in active_assets:
        try:
            raw_df, src = fetch_asset_ohlcv(asset)
            enriched = compute_indicators(raw_df)
            sig = evaluate_closed_candle(asset, enriched, src)
            if not sig:
                continue
            if state.get(asset["name"]) == sig["signature"]:
                print(f"[{asset['name']}] Duplicate signal suppressed.")
                continue
            send_telegram_alert(format_telegram_html(sig))
            state[asset["name"]] = sig["signature"]
            changed = True
            print(f"[{asset['name']}] Sent {sig['signal']} alert ({sig['signature']}).")
        except Exception as exc:
            print(f"[{asset['name']}] Error: {exc}", file=sys.stderr)
    return changed


def main() -> None:
    load_local_env()
    parser = argparse.ArgumentParser(description="Multi-Asset 1-Min Automated Confluence Signal Bot.")
    parser.add_argument("--ignore-hours", action="store_true", help="Scan all markets even when closed.")
    parser.add_argument("--test-alert", action="store_true", help="Send one live-data test alert to Telegram.")
    parser.add_argument(
        "--loop-minutes",
        type=int,
        default=int(os.getenv("BOT_LOOP_MINUTES", "1")),
        help="Number of 1-minute scan cycles to run per invocation (use 5 inside 5m GitHub Actions cron).",
    )
    args = parser.parse_args()

    send_test = args.test_alert or os.getenv("SEND_TEST_ALERT", "false").strip().lower() == "true"
    ignore_hours = send_test or args.ignore_hours or os.getenv("IGNORE_MARKET_HOURS", "false").strip().lower() == "true"

    if send_test:
        first_asset = WATCHLIST[0]
        raw_df, src = fetch_asset_ohlcv(first_asset)
        enriched = compute_indicators(raw_df)
        send_telegram_alert(format_test_telegram_html(first_asset, enriched, src))
        print(f"Sent TEST Telegram alert for {first_asset['name']} via {src}.")
        return

    state = load_signal_state()
    cycles = max(1, args.loop_minutes)
    any_changed = False

    for cycle in range(1, cycles + 1):
        started = time.monotonic()
        print(f"--- Scan cycle {cycle}/{cycles} ({datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S IST')}) ---")
        if scan_once(state, ignore_hours=ignore_hours):
            save_signal_state(state)
            any_changed = True
        if cycle < cycles:
            elapsed = time.monotonic() - started
            sleep_sec = max(5.0, 60.0 - elapsed)
            time.sleep(sleep_sec)

    if any_changed:
        save_signal_state(state)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Bot error: {exc}", file=sys.stderr)
        sys.exit(1)
