"""Automated Multi-Indicator Confluence Trading Signal Bot for GitHub Actions + Telegram.

Primary market data: Upstox API v3 (historical + intraday live candles) using UPSTOX_ACCESS_TOKEN,
with optional Yahoo Finance fallback if UPSTOX_ACCESS_TOKEN is not set.
Evaluates strictly on confirmed closed candles (no repainting), filters sideways chop via
ADX(14) > 25, calculates dynamic ATR(14) SL/TP levels, and tracks state in last_signal.txt.
"""

from __future__ import annotations

import argparse
import html
import os
import sys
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
# User Configuration (Easy to Change)
# =============================================================================
UPSTOX_INSTRUMENT_KEY = os.getenv("UPSTOX_INSTRUMENT_KEY", "NSE_INDEX|Nifty 50").strip()
TICKER = os.getenv("BOT_TICKER", "^NSEI")            # Fallback Yahoo ticker
ASSET_NAME = os.getenv("BOT_ASSET_NAME", "NIFTY 50") # Display name in Telegram alert
INTERVAL = os.getenv("BOT_INTERVAL", "5m")           # "1m", "3m", "5m", "15m", "30m", "1h"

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

STATE_FILE = Path(__file__).resolve().parent / "last_signal.txt"
IST = ZoneInfo("Asia/Kolkata")
UPSTOX_BASE = "https://api.upstox.com"


def load_local_env() -> None:
    """Load local .env when running on your Mac/server (GitHub Actions injects env via Secrets)."""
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


def is_indian_market_hours(now_ist: datetime | None = None) -> bool:
    """Return True during NSE regular market hours: Mon-Fri, 09:15 to 15:15 IST."""
    dt = now_ist or datetime.now(IST)
    if dt.weekday() >= 5:
        return False
    hhmm = dt.hour * 100 + dt.minute
    return 915 <= hhmm <= 1515


def read_last_signal() -> str:
    if not STATE_FILE.exists():
        return ""
    return STATE_FILE.read_text(encoding="utf-8").strip()


def write_last_signal(signature: str) -> None:
    STATE_FILE.write_text(signature + "\n", encoding="utf-8")


# =============================================================================
# Market Data Fetching (Upstox API v3 Primary + Yahoo Finance Fallback)
# =============================================================================
def fetch_ohlcv_upstox(instrument_key: str, interval: str, lookback_days: int = 25) -> pd.DataFrame:
    """Fetch historical + today's intraday candles from Upstox API v3."""
    token = os.getenv("UPSTOX_ACCESS_TOKEN", "").strip()
    if not token:
        raise RuntimeError("UPSTOX_ACCESS_TOKEN is not set.")
    if interval not in INTERVAL_MAP:
        raise ValueError(f"Unsupported interval '{interval}'. Choose from: {', '.join(INTERVAL_MAP)}")

    unit, num, bar_seconds = INTERVAL_MAP[interval]
    enc_key = urllib.parse.quote(instrument_key, safe="")
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}

    today = datetime.now(IST).date()
    start_date = today - timedelta(days=lookback_days)
    end_date = today - timedelta(days=1)

    hist_url = f"{UPSTOX_BASE}/v3/historical-candle/{enc_key}/{unit}/{num}/{end_date}/{start_date}"
    intra_url = f"{UPSTOX_BASE}/v3/historical-candle/intraday/{enc_key}/{unit}/{num}"

    raw_rows: list[list] = []
    for url in (hist_url, intra_url):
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
        # Drop any currently forming candle (anti-repainting)
        if ts.to_pydatetime() + timedelta(seconds=bar_seconds + 5) > now_ist:
            continue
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
        raise RuntimeError(f"No closed Upstox candles available for {instrument_key} ({interval}).")

    df = pd.DataFrame(records).drop_duplicates(subset=["ts"]).set_index("ts").sort_index()
    return df


def fetch_ohlcv_yfinance(ticker: str, interval: str) -> pd.DataFrame:
    period = "15d" if interval in ("1m", "3m", "5m") else "30d"
    df = yf.download(ticker, interval=interval, period=period, progress=False, auto_adjust=False)
    if df is None or df.empty:
        raise RuntimeError(f"No Yahoo Finance data returned for {ticker} ({interval}).")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] for col in df.columns]
    df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna()
    df.index = df.index.tz_localize("UTC").tz_convert(IST) if df.index.tz is None else df.index.tz_convert(IST)
    # Drop the last (potentially forming) bar for Yahoo Finance
    return df.iloc[:-1] if len(df) > 1 else df


def fetch_ohlcv() -> tuple[pd.DataFrame, str]:
    """Use Upstox API v3 when UPSTOX_ACCESS_TOKEN is configured; otherwise fall back to Yahoo Finance."""
    if os.getenv("UPSTOX_ACCESS_TOKEN", "").strip():
        lookback = 35 if INTERVAL in ("15m", "30m", "1h") else 25
        return fetch_ohlcv_upstox(UPSTOX_INSTRUMENT_KEY, INTERVAL, lookback_days=lookback), "Upstox Live v3"
    return fetch_ohlcv_yfinance(TICKER, INTERVAL), "Yahoo Finance"


# =============================================================================
# Indicator Computation & Confluence Evaluation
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
            [
                data["high"] - data["low"],
                (data["high"] - prev_close).abs(),
                (data["low"] - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1)
        data["atr"] = tr.ewm(alpha=1 / ATR_LEN, adjust=False).mean()

        up_move = data["high"].diff()
        down_move = -data["low"].diff()
        plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
        minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
        atr_smooth = tr.ewm(alpha=1 / ADX_LEN, adjust=False).mean().replace(0, np.nan)
        plus_di = 100.0 * pd.Series(plus_dm, index=data.index).ewm(alpha=1 / ADX_LEN, adjust=False).mean() / atr_smooth
        minus_di = 100.0 * pd.Series(minus_dm, index=data.index).ewm(alpha=1 / ADX_LEN, adjust=False).mean() / atr_smooth
        dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
        data["adx"] = dx.ewm(alpha=1 / ADX_LEN, adjust=False).mean()

    return data.dropna(subset=["ema21", "ema50", "ema200", "rsi", "atr", "adx"])


def evaluate_closed_candle(df: pd.DataFrame, data_source: str) -> dict | None:
    if len(df) < 2:
        print("Not enough indicator-warmed closed candles yet.")
        return None

    # Forming candles are already excluded during fetch; iloc[-1] is strictly the latest CLOSED candle
    bar = df.iloc[-1]
    bar_ts = df.index[-1]

    close = float(bar["close"])
    ema21 = float(bar["ema21"])
    ema50 = float(bar["ema50"])
    ema200 = float(bar["ema200"])
    rsi = float(bar["rsi"])
    adx = float(bar["adx"])
    atr = float(bar["atr"])

    print(
        f"[{data_source}] Closed Bar {bar_ts.strftime('%Y-%m-%d %H:%M IST')} | "
        f"Close={close:.2f} | EMA21={ema21:.2f} | EMA50={ema50:.2f} | EMA200={ema200:.2f} | "
        f"RSI={rsi:.1f} | ADX={adx:.1f} | ATR={atr:.2f}"
    )

    if adx <= ADX_MIN or atr <= 0:
        print(f"NO_TRADE: ADX ({adx:.1f}) <= {ADX_MIN} (sideways/choppy market).")
        return None

    buy_trend = close > ema200 and ema21 > ema50
    buy_momentum = 55.0 < rsi < 70.0

    sell_trend = close < ema200 and ema21 < ema50
    sell_momentum = 30.0 < rsi < 45.0

    if buy_trend and buy_momentum:
        signal_type = "BUY"
        direction = 1
    elif sell_trend and sell_momentum:
        signal_type = "SELL"
        direction = -1
    else:
        print("NO_TRADE: Trend and RSI confluence conditions not met.")
        return None

    risk = ATR_SL_MULT * atr
    sl = close - direction * risk
    tp1 = close + direction * risk * RR_TP1
    tp2 = close + direction * risk * RR_TP2
    risk_pct = (risk / close) * 100.0 if close > 0 else 0.0

    return {
        "asset": ASSET_NAME,
        "instrument": UPSTOX_INSTRUMENT_KEY if data_source.startswith("Upstox") else TICKER,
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
        "signature": f"{bar_ts.isoformat()}|{UPSTOX_INSTRUMENT_KEY}|{INTERVAL}|{signal_type}",
    }


def format_telegram_html(sig: dict) -> str:
    icon = "🟢" if sig["signal"] == "BUY" else "🔴"
    asset = html.escape(sig["asset"])
    inst = html.escape(sig["instrument"])
    src = html.escape(sig["data_source"])
    tf = html.escape(sig["interval"])
    ts = html.escape(sig["timestamp_ist"])

    return (
        f"🚨 <b>{icon} {sig['signal']} SIGNAL — {asset}</b> 🚨\n"
        f"📡 <b>Feed:</b> {src} ({inst})\n"
        f"⏱ <b>Timeframe:</b> {tf} (Closed Candle) | 🕒 {ts}\n\n"
        f"🎯 <b>Trade Levels (ATR-Based):</b>\n"
        f"• <b>Entry Price:</b> ₹{sig['entry']:.2f}\n"
        f"• <b>Stop-Loss:</b> ₹{sig['sl']:.2f} <i>(1.5× ATR | Risk: {sig['risk_pct']:.2f}%)</i>\n"
        f"• <b>Target 1:</b> ₹{sig['tp1']:.2f} <i>(R:R 1:{sig['rr_tp1']})</i>\n"
        f"• <b>Target 2:</b> ₹{sig['tp2']:.2f} <i>(R:R 1:{sig['rr_tp2']})</i>\n\n"
        f"📊 <b>Confluence Confirmation:</b>\n"
        f"• <b>Trend:</b> Price vs EMA200 &amp; EMA21/EMA50 aligned\n"
        f"• <b>Momentum &amp; Strength:</b> RSI(14) = {sig['rsi']} | ADX(14) = {sig['adx']} | ATR(14) = {sig['atr']}\n\n"
        f"⚠️ <i>For educational &amp; research purposes only. Not SEBI-registered investment advice.</i>"
    )


def send_telegram_alert(message_html: str) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        raise RuntimeError("Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID environment variable.")

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    resp = requests.post(
        url,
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


def format_test_telegram_html(df: pd.DataFrame, data_source: str) -> str:
    bar = df.iloc[-1]
    bar_ts = df.index[-1]
    close = float(bar["close"])
    atr = float(bar["atr"])
    rsi = float(bar["rsi"])
    adx = float(bar["adx"])
    risk = ATR_SL_MULT * atr
    sl = close - risk
    tp1 = close + risk * RR_TP1
    tp2 = close + risk * RR_TP2
    risk_pct = (risk / close) * 100.0 if close > 0 else 0.0
    inst = html.escape(UPSTOX_INSTRUMENT_KEY if data_source.startswith("Upstox") else TICKER)
    return (
        f"🧪 <b>TEST CALL — {html.escape(ASSET_NAME)} (Pipeline Verified)</b> 🧪\n"
        f"📡 <b>Feed:</b> {html.escape(data_source)} ({inst})\n"
        f"⏱ <b>Timeframe:</b> {html.escape(INTERVAL)} | 🕒 {html.escape(bar_ts.strftime('%Y-%m-%d %H:%M IST'))}\n\n"
        f"🎯 <b>Sample ATR Levels from Live Closed Bar:</b>\n"
        f"• <b>Close Price:</b> ₹{close:.2f}\n"
        f"• <b>Sample SL (1.5× ATR):</b> ₹{sl:.2f} <i>(Risk: {risk_pct:.2f}%)</i>\n"
        f"• <b>Sample TP1 (1:{RR_TP1}):</b> ₹{tp1:.2f}\n"
        f"• <b>Sample TP2 (1:{RR_TP2}):</b> ₹{tp2:.2f}\n\n"
        f"📊 <b>Live Indicators:</b> RSI(14) = {rsi:.1f} | ADX(14) = {adx:.1f} | ATR(14) = {atr:.2f}\n"
        f"⚠️ <i>Test message only — NOT a live trade signal.</i>"
    )


def main() -> None:
    load_local_env()
    parser = argparse.ArgumentParser(description="Automated Nifty 50 Confluence Signal Bot (Upstox v3).")
    parser.add_argument("--ignore-hours", action="store_true", help="Run even outside NSE market hours.")
    parser.add_argument("--test-alert", action="store_true", help="Fetch live data and send a test Telegram alert.")
    args = parser.parse_args()

    send_test = args.test_alert or os.getenv("SEND_TEST_ALERT", "false").strip().lower() == "true"
    ignore_hours = send_test or args.ignore_hours or os.getenv("IGNORE_MARKET_HOURS", "false").strip().lower() == "true"
    if not ignore_hours and not is_indian_market_hours():
        print("Outside NSE market hours (Mon-Fri 09:15-15:15 IST). Exiting quietly.")
        return

    raw_df, data_source = fetch_ohlcv()
    enriched_df = compute_indicators(raw_df)

    if send_test:
        msg = format_test_telegram_html(enriched_df, data_source)
        send_telegram_alert(msg)
        print(f"Sent TEST Telegram alert using live {data_source} data.")
        return

    signal = evaluate_closed_candle(enriched_df, data_source)
    if not signal:
        return

    if read_last_signal() == signal["signature"]:
        print(f"Duplicate signal suppressed: {signal['signature']}")
        return

    msg = format_telegram_html(signal)
    send_telegram_alert(msg)
    write_last_signal(signal["signature"])
    print(f"Sent {signal['signal']} alert and updated {STATE_FILE.name}: {signal['signature']}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Bot error: {exc}", file=sys.stderr)
        sys.exit(1)
