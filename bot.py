"""Institutional-Grade Multi-Asset, Multi-TF (1m/3m/5m/15m) Options Signal Bot.

Built for high reliability and transparent tracking in Telegram groups:
- Multi-Market: Indian Equities/Index (Upstox v3 + v2 Live Option Chain), Commodities (Yahoo + GLD/SLV/USO
  options), and US Equities/ETF (Yahoo + live option chains).
- Multi-Timeframe (1m, 3m, 5m, 15m): Strict zero-repainting closed candles, HTF trend alignment filter
  (lower TFs must agree with 15m trend), volume surge confirmation, and automatic merging when multiple TFs
  fire on the same asset in the same cycle (zero spam).
- Best Option Strike & Targets: Selects liquid ~0.55 Delta Call/Put strikes (auto-rolling 0-DTE expiries,
  rejecting wide illiquid spreads > 6%) with Delta-Gamma projected Option Entry, SL, Target 1, and Target 2.
- Live Trade Lifecycle Tracking: Automatically replies to the original Telegram call when Target 1 hits
  (trailing SL to breakeven), Target 2 hits, Stop-Loss hits, or EOD square-off occurs.
- Fault Tolerance: HTTP retries with backoff, stale-candle rejection, per-asset cooldowns, atomic state
  persistence (bot_state.json), and optional ADMIN_CHAT_ID health alerts on Upstox auth errors.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import sys
import time
import urllib.parse
from datetime import date, datetime, timedelta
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
# User Configuration — Add/Remove Timeframes, Symbols & Guardrails Here
# =============================================================================
TIMEFRAMES: list[str] = [
    tf.strip()
    for tf in os.getenv("BOT_TIMEFRAMES", "1m,3m,5m,15m").split(",")
    if tf.strip()
]

WATCHLIST: list[dict] = [
    # --- Indian Index & NSE Equities (Upstox v3 candles + Upstox v2 live option chain) ---
    {
        "name": "NIFTY 50",
        "market": "IN_EQUITY",
        "currency": "₹",
        "upstox_key": "NSE_INDEX|Nifty 50",
        "yf_ticker": "^NSEI",
        "option_cycle": "weekly",
        "strike_step": 50,
        "has_volume": False,
    },
    {
        "name": "RELIANCE",
        "market": "IN_EQUITY",
        "currency": "₹",
        "upstox_key": "NSE_EQ|INE002A01018",
        "yf_ticker": "RELIANCE.NS",
        "option_cycle": "monthly",
        "strike_step": 20,
        "has_volume": True,
    },
    {
        "name": "HDFCBANK",
        "market": "IN_EQUITY",
        "currency": "₹",
        "upstox_key": "NSE_EQ|INE040A01034",
        "yf_ticker": "HDFCBANK.NS",
        "option_cycle": "monthly",
        "strike_step": 20,
        "has_volume": True,
    },
    {
        "name": "ICICIBANK",
        "market": "IN_EQUITY",
        "currency": "₹",
        "upstox_key": "NSE_EQ|INE090A01021",
        "yf_ticker": "ICICIBANK.NS",
        "option_cycle": "monthly",
        "strike_step": 20,
        "has_volume": True,
    },
    {
        "name": "TCS",
        "market": "IN_EQUITY",
        "currency": "₹",
        "upstox_key": "NSE_EQ|INE467B01029",
        "yf_ticker": "TCS.NS",
        "option_cycle": "monthly",
        "strike_step": 50,
        "has_volume": True,
    },
    # --- Commodities (Futures signals + liquid ETF options via GLD/SLV/USO) ---
    {
        "name": "GOLD",
        "market": "COMMODITY",
        "currency": "$",
        "upstox_key": "",
        "yf_ticker": "GC=F",
        "option_yf_ticker": "GLD",
        "has_volume": True,
    },
    {
        "name": "SILVER",
        "market": "COMMODITY",
        "currency": "$",
        "upstox_key": "",
        "yf_ticker": "SI=F",
        "option_yf_ticker": "SLV",
        "has_volume": True,
    },
    {
        "name": "CRUDE OIL",
        "market": "COMMODITY",
        "currency": "$",
        "upstox_key": "",
        "yf_ticker": "CL=F",
        "option_yf_ticker": "USO",
        "has_volume": True,
    },
    # --- US Equities & ETF (NYSE / NASDAQ hours + Yahoo live option chains) ---
    {"name": "AAPL", "market": "US_EQUITY", "currency": "$", "upstox_key": "", "yf_ticker": "AAPL", "has_volume": True},
    {"name": "NVDA", "market": "US_EQUITY", "currency": "$", "upstox_key": "", "yf_ticker": "NVDA", "has_volume": True},
    {"name": "TSLA", "market": "US_EQUITY", "currency": "$", "upstox_key": "", "yf_ticker": "TSLA", "has_volume": True},
    {"name": "MSFT", "market": "US_EQUITY", "currency": "$", "upstox_key": "", "yf_ticker": "MSFT", "has_volume": True},
    {"name": "QQQ (NASDAQ)", "market": "US_EQUITY", "currency": "$", "upstox_key": "", "yf_ticker": "QQQ", "has_volume": True},
]

INTERVAL_MAP: dict[str, tuple[str, int, int]] = {
    "1m": ("minutes", 1, 60),
    "3m": ("minutes", 3, 180),
    "5m": ("minutes", 5, 300),
    "15m": ("minutes", 15, 900),
    "30m": ("minutes", 30, 1800),
    "1h": ("hours", 1, 3600),
}

RESAMPLE_RULES: dict[str, tuple[str, str, int]] = {
    "1m": ("1m", "", 60),
    "3m": ("1m", "3min", 180),
    "5m": ("5m", "", 300),
    "15m": ("5m", "15min", 900),
    "30m": ("5m", "30min", 1800),
    "1h": ("5m", "60min", 3600),
}

TF_PRIORITY = {"1m": 1, "3m": 2, "5m": 3, "15m": 4, "30m": 5, "1h": 6}

# Strategy & Trust Guardrails
EMA_FAST = 21
EMA_SLOW = 50
EMA_TREND = 200
RSI_LEN = 14
ADX_LEN = 14
ATR_LEN = 14

ADX_MIN = 25.0
ADX_STRONG = 30.0
VOL_SURGE_MULT = 1.05       # Require closed bar volume >= 1.05x 20-bar avg (when volume exists)
ATR_SL_MULT = 1.5
RR_TP1 = 1.5
RR_TP2 = 2.5

SIGNAL_COOLDOWN_MINUTES = int(os.getenv("SIGNAL_COOLDOWN_MINUTES", "15"))
REQUIRE_HTF_ALIGNMENT = os.getenv("REQUIRE_HTF_ALIGNMENT", "true").strip().lower() == "true"

# Option Strike Selection Parameters
TARGET_DELTA = 0.55
MIN_ABS_DELTA = 0.38
MAX_ABS_DELTA = 0.72
MAX_BID_ASK_SPREAD_PCT = 0.06  # Reject illiquid strikes with >6% bid-ask spread
MAX_OPT_SL_PCT = 0.35          # Cap option SL at 35% of premium

STATE_FILE = Path(__file__).resolve().parent / "bot_state.json"
IST = ZoneInfo("Asia/Kolkata")
US_EASTERN = ZoneInfo("America/New_York")
UPSTOX_BASE = "https://api.upstox.com"


def load_local_env() -> None:
    """Load local .env when running on Mac/server (GitHub Actions injects Secrets via env)."""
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
# Resilient HTTP Helper & Admin Health Alerts
# =============================================================================
def _request_with_retry(
    method: str,
    url: str,
    *,
    headers: dict | None = None,
    params: dict | None = None,
    json_body: dict | None = None,
    timeout: int = 20,
    retries: int = 3,
) -> requests.Response:
    """Execute an HTTP request with exponential backoff on transient 429/5xx/network errors."""
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.request(
                method,
                url,
                headers=headers,
                params=params,
                json=json_body,
                timeout=timeout,
            )
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(1.5 * attempt)
                continue
            return resp
        except Exception as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"HTTP {method} {url} failed after {retries} attempts: {last_exc}")


def notify_admin_once_daily(state: dict, alert_key: str, text_html: str) -> None:
    """Send operational error alerts (e.g. expired Upstox token) to ADMIN_CHAT_ID at most once/day."""
    admin_chat = os.getenv("ADMIN_CHAT_ID", "").strip()
    if not admin_chat:
        return
    today_str = datetime.now(IST).date().isoformat()
    sent_log = state.setdefault("admin_alerts", {})
    if sent_log.get(alert_key) == today_str:
        return
    try:
        send_telegram_alert(text_html, chat_id_override=admin_chat)
        sent_log[alert_key] = today_str
    except Exception as exc:
        print(f"[ADMIN ALERT FAILED] {exc}", file=sys.stderr)


# =============================================================================
# Per-Market Trading Hours & Atomic State Persistence
# =============================================================================
def is_market_open(market: str, now_utc: datetime | None = None) -> bool:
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


def is_eod_squareoff_window(market: str, now_utc: datetime | None = None) -> bool:
    """Return True near market close so open intraday calls are cleanly closed out."""
    now = now_utc or datetime.now(IST)
    if market == "IN_EQUITY":
        dt = now.astimezone(IST)
        return dt.weekday() < 5 and (dt.hour * 100 + dt.minute) >= 1515
    if market == "COMMODITY":
        dt = now.astimezone(IST)
        return dt.weekday() < 5 and (dt.hour * 100 + dt.minute) >= 2325
    if market == "US_EQUITY":
        dt = now.astimezone(US_EASTERN)
        return dt.weekday() < 5 and (dt.hour * 100 + dt.minute) >= 1555
    return False


def load_bot_state() -> dict:
    default = {"last_signals": {}, "cooldowns": {}, "open_trades": {}, "admin_alerts": {}}
    if not STATE_FILE.exists():
        return default
    try:
        data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for k, v in default.items():
                data.setdefault(k, v)
            return data
    except Exception:
        pass
    return default


def save_bot_state(state: dict) -> None:
    tmp = STATE_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(STATE_FILE)


def is_on_cooldown(state: dict, asset_name: str, signal_type: str, now_ist: datetime | None = None) -> bool:
    now = now_ist or datetime.now(IST)
    key = f"{asset_name}|{signal_type}"
    last_iso = state.get("cooldowns", {}).get(key)
    if not last_iso:
        return False
    try:
        last_dt = datetime.fromisoformat(last_iso)
        return (now - last_dt) < timedelta(minutes=SIGNAL_COOLDOWN_MINUTES)
    except Exception:
        return False


def mark_cooldown(state: dict, asset_name: str, signal_type: str, now_ist: datetime | None = None) -> None:
    now = now_ist or datetime.now(IST)
    state.setdefault("cooldowns", {})[f"{asset_name}|{signal_type}"] = now.isoformat()


# =============================================================================
# Market Data Fetching (Upstox API v3 for India + Yahoo Finance for Global)
# =============================================================================
def fetch_ohlcv_upstox(instrument_key: str, interval: str, state: dict | None = None) -> pd.DataFrame:
    token = os.getenv("UPSTOX_ACCESS_TOKEN", "").strip()
    if not token:
        raise RuntimeError("UPSTOX_ACCESS_TOKEN is not set.")
    if interval not in INTERVAL_MAP:
        raise ValueError(f"Unsupported interval '{interval}'.")

    unit, num, bar_seconds = INTERVAL_MAP[interval]
    enc_key = urllib.parse.quote(instrument_key, safe="")
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}

    lookback_days = 7 if interval == "1m" else 25
    today = datetime.now(IST).date()
    start_date = today - timedelta(days=lookback_days)
    end_date = today - timedelta(days=1)

    raw_rows: list[list] = []
    for url in (
        f"{UPSTOX_BASE}/v3/historical-candle/{enc_key}/{unit}/{num}/{end_date}/{start_date}",
        f"{UPSTOX_BASE}/v3/historical-candle/intraday/{enc_key}/{unit}/{num}",
    ):
        resp = _request_with_retry("GET", url, headers=headers, timeout=20)
        if resp.status_code == 401 and state is not None:
            notify_admin_once_daily(
                state,
                "upstox_401",
                "⚠️ <b>Bot Health Alert:</b> Upstox API returned <code>401 Unauthorized</code>. "
                "Please refresh <code>UPSTOX_ACCESS_TOKEN</code> in GitHub Secrets. Bot fell back to Yahoo Finance.",
            )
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
    period = "5d" if interval == "1m" else "25d" if interval == "5m" else "30d"
    df = yf.download(ticker, interval=interval, period=period, progress=False, auto_adjust=False)
    if df is None or df.empty:
        raise RuntimeError(f"No Yahoo Finance data for {ticker} ({interval}).")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] for col in df.columns]
    df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna()
    df.index = df.index.tz_localize("UTC").tz_convert(IST) if df.index.tz is None else df.index.tz_convert(IST)
    return df.iloc[:-1] if len(df) > 1 else df  # Drop forming bar


def fetch_base_ohlcv(asset: dict, base_tf: str, state: dict | None = None) -> tuple[pd.DataFrame, str]:
    upstox_key = str(asset.get("upstox_key", "")).strip()
    if upstox_key and os.getenv("UPSTOX_ACCESS_TOKEN", "").strip():
        try:
            return fetch_ohlcv_upstox(upstox_key, base_tf, state=state), "Upstox Live v3"
        except Exception as exc:
            print(f"[{asset['name']} {base_tf}] Upstox fallback to Yahoo Finance: {exc}")
    return fetch_ohlcv_yfinance(asset["yf_ticker"], base_tf), "Yahoo Finance"


def resample_closed_bars(df: pd.DataFrame, rule: str, bar_seconds: int, now_ist: datetime | None = None) -> pd.DataFrame:
    if not rule:
        return df
    res = (
        df.resample(rule, label="left", closed="left")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna()
    )
    if res.empty:
        return res
    now = now_ist or datetime.now(IST)
    if res.index[-1].to_pydatetime() + timedelta(seconds=bar_seconds + 5) > now:
        res = res.iloc[:-1]
    return res


def is_bar_fresh(bar_ts: pd.Timestamp, bar_seconds: int, now_ist: datetime | None = None) -> bool:
    """Reject stale candles during live sessions so the group never gets delayed/old signals."""
    now = now_ist or datetime.now(IST)
    age_seconds = (now - bar_ts.to_pydatetime()).total_seconds()
    max_allowed = max(bar_seconds * 4, 1200)  # At most 4 bars or 20 minutes old
    return 0 <= age_seconds <= max_allowed


def fetch_multi_tf_ohlcv(asset: dict, timeframes: list[str], state: dict | None = None) -> dict[str, tuple[pd.DataFrame, str]]:
    """Fetch only minimal base intervals (1m & 5m) and derive all requested timeframes + 15m HTF."""
    tfs_to_build = list(dict.fromkeys(list(timeframes) + (["15m"] if REQUIRE_HTF_ALIGNMENT else [])))
    base_needed = sorted({RESAMPLE_RULES[tf][0] for tf in tfs_to_build if tf in RESAMPLE_RULES})
    base_cache: dict[str, tuple[pd.DataFrame, str]] = {}

    for btf in base_needed:
        try:
            base_cache[btf] = fetch_base_ohlcv(asset, btf, state=state)
        except Exception as exc:
            print(f"[{asset['name']}] Base {btf} fetch failed: {exc}", file=sys.stderr)

    out: dict[str, tuple[pd.DataFrame, str]] = {}
    for tf in tfs_to_build:
        if tf not in RESAMPLE_RULES:
            continue
        base_tf, rule, bar_sec = RESAMPLE_RULES[tf]
        if base_tf not in base_cache:
            continue
        base_df, src = base_cache[base_tf]
        derived = resample_closed_bars(base_df, rule, bar_sec)
        if not derived.empty:
            out[tf] = (derived, src)
    return out


# =============================================================================
# Indicator Computation, HTF Alignment & Confluence Strategy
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

    data["vol_sma20"] = data["volume"].rolling(20, min_periods=5).mean()
    return data.dropna(subset=["ema21", "ema50", "ema200", "rsi", "atr", "adx"])


def get_htf_bias(htf_df: pd.DataFrame | None) -> str | None:
    """Return 'BUY' if 15m close > EMA50 and EMA21 >= EMA50, 'SELL' if opposite, else None."""
    if htf_df is None or len(htf_df) < 2:
        return None
    bar = htf_df.iloc[-1]
    c, e21, e50 = float(bar["close"]), float(bar["ema21"]), float(bar["ema50"])
    if c > e50 and e21 >= e50:
        return "BUY"
    if c < e50 and e21 <= e50:
        return "SELL"
    return None


def evaluate_closed_candle(
    asset: dict,
    df: pd.DataFrame,
    data_source: str,
    timeframe: str,
    htf_bias: str | None = None,
    ignore_freshness: bool = False,
) -> dict | None:
    if len(df) < 2:
        return None

    bar = df.iloc[-1]
    bar_ts = df.index[-1]
    bar_seconds = RESAMPLE_RULES.get(timeframe, ("5m", "", 300))[2]

    if not ignore_freshness and not is_bar_fresh(bar_ts, bar_seconds):
        print(f"[{asset['name']} | {timeframe}] Skipping stale bar ({bar_ts.strftime('%Y-%m-%d %H:%M IST')}).")
        return None

    close, ema21, ema50, ema200 = float(bar["close"]), float(bar["ema21"]), float(bar["ema50"]), float(bar["ema200"])
    rsi, adx, atr = float(bar["rsi"]), float(bar["adx"]), float(bar["atr"])
    vol = float(bar.get("volume", 0.0) or 0.0)
    vol_avg = float(bar.get("vol_sma20", 0.0) or 0.0)
    vol_ratio = (vol / vol_avg) if (asset.get("has_volume", True) and vol > 0 and vol_avg > 0) else None

    print(
        f"[{asset['market']} | {asset['name']} | {timeframe} | {data_source}] "
        f"{bar_ts.strftime('%H:%M IST')} Close={close:.2f} RSI={rsi:.1f} ADX={adx:.1f} ATR={atr:.2f} HTF={htf_bias}"
    )

    if adx <= ADX_MIN or atr <= 0:
        return None

    if close > ema200 and ema21 > ema50 and (55.0 < rsi < 70.0):
        signal_type, direction = "BUY", 1
    elif close < ema200 and ema21 < ema50 and (30.0 < rsi < 45.0):
        signal_type, direction = "SELL", -1
    else:
        return None

    # Higher-timeframe alignment guardrail for fast timeframes (1m, 3m, 5m)
    if REQUIRE_HTF_ALIGNMENT and timeframe in ("1m", "3m", "5m") and htf_bias and htf_bias != signal_type:
        print(f"[{asset['name']} | {timeframe}] Filtered {signal_type}: conflicts with 15m HTF bias ({htf_bias}).")
        return None

    # Volume confirmation guardrail for equities/commodities with reliable volume
    if vol_ratio is not None and vol_ratio < VOL_SURGE_MULT:
        print(f"[{asset['name']} | {timeframe}] Filtered {signal_type}: weak volume ({vol_ratio:.2f}x avg).")
        return None

    # Transparent confidence grade
    is_a_plus = (adx >= ADX_STRONG) and (htf_bias == signal_type or timeframe == "15m") and (vol_ratio is None or vol_ratio >= 1.25)
    grade = "A+ (High Conviction)" if is_a_plus else "A (Standard Confluence)"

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
        "interval": timeframe,
        "timeframes": [timeframe],
        "signal": signal_type,
        "grade": grade,
        "htf_bias": htf_bias or "N/A",
        "vol_ratio": round(vol_ratio, 2) if vol_ratio is not None else None,
        "entry": round(close, 2),
        "sl": round(sl, 2),
        "tp1": round(tp1, 2),
        "tp2": round(tp2, 2),
        "risk_points": round(risk, 4),
        "risk_pct": round(risk_pct, 2),
        "rr_tp1": RR_TP1,
        "rr_tp2": RR_TP2,
        "rsi": round(rsi, 1),
        "adx": round(adx, 1),
        "atr": round(atr, 2),
        "timestamp_ist": bar_ts.strftime("%Y-%m-%d %H:%M IST"),
        "state_key": f"{asset['name']}|{timeframe}",
        "signature": f"{bar_ts.isoformat()}|{asset['name']}|{timeframe}|{signal_type}",
    }


# =============================================================================
# Best Option Strike Selection & Delta-Gamma Target Calculation
# =============================================================================
def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def estimate_bs_greeks(spot: float, strike: float, dte: int, iv: float, is_call: bool, r: float = 0.05) -> tuple[float, float]:
    t = max(dte, 1) / 365.0
    sigma = iv if 0.05 <= iv <= 3.0 else 0.25
    if spot <= 0 or strike <= 0:
        return (0.55 if is_call else -0.55), 0.0
    vol_sqrt_t = sigma * math.sqrt(t)
    d1 = (math.log(spot / strike) + (r + 0.5 * sigma * sigma) * t) / vol_sqrt_t
    delta = _norm_cdf(d1) if is_call else (_norm_cdf(d1) - 1.0)
    gamma = _norm_pdf(d1) / (spot * vol_sqrt_t)
    return delta, gamma


def compute_option_targets(
    entry_premium: float,
    risk_move: float,
    tp1_move: float,
    tp2_move: float,
    abs_delta: float,
    gamma: float,
) -> dict:
    d = min(max(abs_delta, 0.35), 0.78)
    g = max(0.0, gamma)

    sl_drop = max(d * risk_move - 0.5 * g * (risk_move ** 2), 0.40 * d * risk_move)
    sl_drop = min(sl_drop, entry_premium * MAX_OPT_SL_PCT)
    opt_sl = max(0.05, entry_premium - sl_drop)

    tp1_gain = d * tp1_move + 0.5 * g * (tp1_move ** 2)
    tp2_gain = d * tp2_move + 0.5 * g * (tp2_move ** 2)

    opt_tp1 = entry_premium + tp1_gain
    opt_tp2 = entry_premium + tp2_gain

    actual_risk = max(entry_premium - opt_sl, 0.01)
    sl_pct = (actual_risk / entry_premium) * 100.0 if entry_premium > 0 else 0.0
    tp1_pct = (tp1_gain / entry_premium) * 100.0 if entry_premium > 0 else 0.0
    tp2_pct = (tp2_gain / entry_premium) * 100.0 if entry_premium > 0 else 0.0

    return {
        "opt_entry": round(entry_premium, 2),
        "opt_sl": round(opt_sl, 2),
        "opt_tp1": round(opt_tp1, 2),
        "opt_tp2": round(opt_tp2, 2),
        "opt_sl_pct": round(sl_pct, 1),
        "opt_tp1_pct": round(tp1_pct, 1),
        "opt_tp2_pct": round(tp2_pct, 1),
        "opt_rr1": round(tp1_gain / actual_risk, 1),
        "opt_rr2": round(tp2_gain / actual_risk, 1),
    }


def _score_candidate(abs_delta: float, oi: float, volume: float, bid: float, ask: float, ltp: float) -> float:
    delta_penalty = abs(abs_delta - TARGET_DELTA) * 12.0
    liquidity_bonus = 0.25 * math.log1p(max(oi, 0.0)) + 0.20 * math.log1p(max(volume, 0.0))
    spread_penalty = 0.0
    if bid > 0 and ask > bid and ltp > 0:
        spread_pct = (ask - bid) / ltp
        spread_penalty = min(spread_pct * 15.0, 5.0)
    return liquidity_bonus - delta_penalty - spread_penalty


def _format_strike_num(strike: float) -> str:
    return str(int(strike)) if float(strike).is_integer() else f"{strike:.1f}"


def _format_oi(oi: float, is_india: bool) -> str:
    if oi <= 0:
        return "N/A"
    if is_india:
        if oi >= 100000:
            return f"{oi / 100000:.2f}L"
        if oi >= 1000:
            return f"{oi / 1000:.1f}K"
    else:
        if oi >= 1000:
            return f"{oi / 1000:.1f}K"
    return str(int(oi))


def _fetch_upstox_option_chain(instrument_key: str, expiry_param: str) -> list[dict]:
    token = os.getenv("UPSTOX_ACCESS_TOKEN", "").strip()
    if not token:
        return []
    resp = _request_with_retry(
        "GET",
        f"{UPSTOX_BASE}/v2/option/chain",
        params={"instrument_key": instrument_key, "expiry_date": expiry_param},
        headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
        timeout=20,
    )
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("status") != "success":
        raise RuntimeError(f"Upstox option chain error: {payload}")
    return payload.get("data") or []


def select_best_option_upstox(asset: dict, signal_type: str, spot: float, risk_move: float) -> dict | None:
    instrument_key = str(asset.get("upstox_key", "")).strip()
    if not instrument_key or not os.getenv("UPSTOX_ACCESS_TOKEN", "").strip():
        return None

    is_weekly = asset.get("option_cycle") == "weekly"
    primary_exp = "current_week" if is_weekly else "current_month"
    roll_exp = "next_week" if is_weekly else "next_month"

    chain = _fetch_upstox_option_chain(instrument_key, primary_exp)
    if not chain:
        return None

    today_ist = datetime.now(IST).date()
    first_expiry_str = str(chain[0].get("expiry", ""))
    dte = 1
    try:
        exp_date = date.fromisoformat(first_expiry_str)
        dte = (exp_date - today_ist).days
        if dte <= 0:
            rolled = _fetch_upstox_option_chain(instrument_key, roll_exp)
            if rolled:
                chain = rolled
                first_expiry_str = str(chain[0].get("expiry", ""))
                dte = max((date.fromisoformat(first_expiry_str) - today_ist).days, 1)
    except Exception:
        pass

    is_call = signal_type == "BUY"
    side_key = "call_options" if is_call else "put_options"
    opt_suffix = "CE" if is_call else "PE"

    candidates: list[tuple[float, dict]] = []
    fallback_candidates: list[tuple[float, dict]] = []

    for row in chain:
        strike = float(row.get("strike_price") or 0)
        if strike <= 0 or abs(strike - spot) / max(spot, 1.0) > 0.06:
            continue
        opt = row.get(side_key) or {}
        mdata = opt.get("market_data") or {}
        greeks = opt.get("option_greeks") or {}

        ltp = float(mdata.get("ltp") or 0)
        bid = float(mdata.get("bid_price") or 0)
        ask = float(mdata.get("ask_price") or 0)
        oi = float(mdata.get("oi") or 0)
        vol = float(mdata.get("volume") or 0)

        entry_px = ask if (ask > 0 and ltp > 0 and abs(ask - ltp) / ltp <= 0.03) else (ltp if ltp > 0 else (bid + ask) / 2.0)
        if entry_px <= 0:
            continue

        # Liquidity guard: reject illiquid wide spreads (>6%)
        if bid > 0 and ask > bid and ((ask - bid) / entry_px) > MAX_BID_ASK_SPREAD_PCT:
            continue

        raw_delta = float(greeks.get("delta") or 0)
        raw_gamma = float(greeks.get("gamma") or 0)
        iv = float(greeks.get("iv") or 0)
        abs_delta = abs(raw_delta)
        if abs_delta <= 0:
            est_d, est_g = estimate_bs_greeks(spot, strike, dte, (iv / 100.0) if iv > 1 else iv, is_call)
            abs_delta = abs(est_d)
            raw_gamma = est_g

        score = _score_candidate(abs_delta, oi, vol, bid, ask, entry_px)
        item = {
            "contract": f"{asset['name']} {_format_strike_num(strike)} {opt_suffix}",
            "expiry": first_expiry_str,
            "dte": max(dte, 0),
            "strike": strike,
            "opt_type": opt_suffix,
            "entry_px": entry_px,
            "abs_delta": abs_delta,
            "gamma": raw_gamma,
            "iv_pct": round(iv if iv > 1 else iv * 100.0, 1) if iv > 0 else None,
            "oi_str": _format_oi(oi, is_india=True),
            "chain_source": "Upstox Option Chain",
            "currency": "₹",
            "note": "",
        }
        fallback_candidates.append((score, item))
        if MIN_ABS_DELTA <= abs_delta <= MAX_ABS_DELTA:
            candidates.append((score, item))

    pool = candidates or fallback_candidates
    if not pool:
        return None

    best = max(pool, key=lambda x: x[0])[1]
    targets = compute_option_targets(
        entry_premium=best["entry_px"],
        risk_move=risk_move,
        tp1_move=risk_move * RR_TP1,
        tp2_move=risk_move * RR_TP2,
        abs_delta=best["abs_delta"],
        gamma=best["gamma"],
    )
    return {**best, **targets, "delta_display": round(best["abs_delta"] if is_call else -best["abs_delta"], 2)}


def select_best_option_yfinance(asset: dict, signal_type: str, spot: float, risk_pct: float) -> dict | None:
    opt_ticker = str(asset.get("option_yf_ticker") or asset.get("yf_ticker") or "").strip()
    if not opt_ticker or opt_ticker.startswith("^") or opt_ticker.endswith("=F"):
        return None

    tk = yf.Ticker(opt_ticker)
    expiries = list(tk.options or [])
    if not expiries:
        return None

    today_us = datetime.now(US_EASTERN).date()
    chosen_exp = expiries[0]
    chosen_dte = 0
    for exp_str in expiries:
        try:
            dte = (date.fromisoformat(exp_str) - today_us).days
            if dte >= 1:
                chosen_exp = exp_str
                chosen_dte = dte
                break
        except Exception:
            continue

    chain_obj = tk.option_chain(chosen_exp)
    is_call = signal_type == "BUY"
    df_chain = chain_obj.calls if is_call else chain_obj.puts
    if df_chain is None or df_chain.empty:
        return None

    opt_spot = spot
    is_proxy = bool(asset.get("option_yf_ticker"))
    if is_proxy:
        try:
            fast_px = float(tk.fast_info.get("lastPrice") or 0)
            if fast_px > 0:
                opt_spot = fast_px
        except Exception:
            pass

    opt_risk_move = opt_spot * (risk_pct / 100.0)
    opt_suffix = "CALL" if is_call else "PUT"

    candidates: list[tuple[float, dict]] = []
    fallback_candidates: list[tuple[float, dict]] = []

    for _, row in df_chain.iterrows():
        strike = float(row.get("strike") or 0)
        if strike <= 0 or abs(strike - opt_spot) / max(opt_spot, 1.0) > 0.08:
            continue
        ltp = float(row.get("lastPrice") or 0)
        bid = float(row.get("bid") or 0)
        ask = float(row.get("ask") or 0)
        oi = float(row.get("openInterest") or 0) if pd.notna(row.get("openInterest")) else 0.0
        vol = float(row.get("volume") or 0) if pd.notna(row.get("volume")) else 0.0
        iv = float(row.get("impliedVolatility") or 0) if pd.notna(row.get("impliedVolatility")) else 0.25

        mid = (bid + ask) / 2.0 if (bid > 0 and ask > 0) else 0.0
        entry_px = mid if mid > 0 else ltp
        if entry_px <= 0:
            continue

        if bid > 0 and ask > bid and ((ask - bid) / entry_px) > MAX_BID_ASK_SPREAD_PCT:
            continue

        est_delta, est_gamma = estimate_bs_greeks(opt_spot, strike, max(chosen_dte, 1), iv, is_call)
        abs_delta = abs(est_delta)
        score = _score_candidate(abs_delta, oi, vol, bid, ask, entry_px)

        item = {
            "contract": f"{opt_ticker} ${_format_strike_num(strike)} {opt_suffix}",
            "expiry": chosen_exp,
            "dte": max(chosen_dte, 0),
            "strike": strike,
            "opt_type": opt_suffix,
            "entry_px": entry_px,
            "abs_delta": abs_delta,
            "gamma": est_gamma,
            "iv_pct": round(iv * 100.0, 1) if iv > 0 else None,
            "oi_str": _format_oi(oi, is_india=False),
            "chain_source": f"Yahoo Options ({opt_ticker})" if is_proxy else "Yahoo Options",
            "currency": "$",
            "note": f"via {opt_ticker} ETF proxy (spot ${opt_spot:.2f})" if is_proxy else "",
        }
        fallback_candidates.append((score, item))
        if MIN_ABS_DELTA <= abs_delta <= MAX_ABS_DELTA:
            candidates.append((score, item))

    pool = candidates or fallback_candidates
    if not pool:
        return None

    best = max(pool, key=lambda x: x[0])[1]
    targets = compute_option_targets(
        entry_premium=best["entry_px"],
        risk_move=opt_risk_move,
        tp1_move=opt_risk_move * RR_TP1,
        tp2_move=opt_risk_move * RR_TP2,
        abs_delta=best["abs_delta"],
        gamma=best["gamma"],
    )
    return {**best, **targets, "delta_display": round(best["abs_delta"] if is_call else -best["abs_delta"], 2)}


def select_best_option(asset: dict, signal_type: str, spot: float, risk_move: float, risk_pct: float) -> dict | None:
    try:
        if asset["market"] == "IN_EQUITY":
            return select_best_option_upstox(asset, signal_type, spot, risk_move)
        return select_best_option_yfinance(asset, signal_type, spot, risk_pct)
    except Exception as exc:
        print(f"[{asset['name']}] Option chain lookup skipped: {exc}")
        return None


# =============================================================================
# Live Trade Lifecycle Tracking (Target 1 / Target 2 / SL / EOD Updates)
# =============================================================================
def check_open_trade_lifecycle(asset: dict, latest_df: pd.DataFrame, state: dict) -> bool:
    """Check if an active call hit T1, T2, SL, or EOD and send a threaded Telegram reply."""
    open_trades = state.setdefault("open_trades", {})
    trade = open_trades.get(asset["name"])
    if not trade or latest_df.empty:
        return False

    bar = latest_df.iloc[-1]
    high, low, close = float(bar["high"]), float(bar["low"]), float(bar["close"])
    cur = html.escape(trade["currency"])
    side = trade["signal"]
    reply_id = trade.get("message_id")
    contract_line = f" | <code>{html.escape(trade['contract'])}</code>" if trade.get("contract") else ""
    now_str = datetime.now(IST).strftime("%H:%M IST")

    # Determine active SL (trailed to entry/breakeven after T1 is booked)
    active_sl = trade["entry"] if trade.get("tp1_hit") else trade["sl"]
    hit_tp2 = (high >= trade["tp2"]) if side == "BUY" else (low <= trade["tp2"])
    hit_tp1 = (not trade.get("tp1_hit")) and ((high >= trade["tp1"]) if side == "BUY" else (low <= trade["tp1"]))
    hit_sl = (low <= active_sl) if side == "BUY" else (high >= active_sl)

    if hit_tp2:
        msg = (
            f"🏆 <b>TARGET 2 HIT — {html.escape(asset['name'])} ({side})</b>{contract_line}\n"
            f"• <b>Spot Reached:</b> {cur}{trade['tp2']:.2f} (R:R 1:{trade['rr_tp2']}) | 🕒 {now_str}\n"
            f"✅ <i>Full profit target achieved — trade closed.</i>"
        )
        send_telegram_alert(msg, reply_to_message_id=reply_id)
        del open_trades[asset["name"]]
        return True

    if hit_tp1:
        trade["tp1_hit"] = True
        msg = (
            f"✅ <b>TARGET 1 HIT — {html.escape(asset['name'])} ({side})</b>{contract_line}\n"
            f"• <b>Spot Reached:</b> {cur}{trade['tp1']:.2f} (R:R 1:{trade['rr_tp1']}) | 🕒 {now_str}\n"
            f"🛡️ <i>Action: Book partial profits and trail Stop-Loss to Cost ({cur}{trade['entry']:.2f}).</i>"
        )
        send_telegram_alert(msg, reply_to_message_id=reply_id)
        return True

    if hit_sl:
        if trade.get("tp1_hit"):
            msg = (
                f"🛡️ <b>BREAKEVEN EXIT (After T1) — {html.escape(asset['name'])} ({side})</b>{contract_line}\n"
                f"• <b>Remaining Qty Closed at Cost:</b> {cur}{active_sl:.2f} | 🕒 {now_str}\n"
                f"✅ <i>T1 profit locked; remaining position protected at breakeven.</i>"
            )
        else:
            msg = (
                f"🛑 <b>STOP-LOSS HIT — {html.escape(asset['name'])} ({side})</b>{contract_line}\n"
                f"• <b>Spot SL Triggered:</b> {cur}{active_sl:.2f} | 🕒 {now_str}\n"
                f"📌 <i>Risk strictly respected — trade closed.</i>"
            )
        send_telegram_alert(msg, reply_to_message_id=reply_id)
        del open_trades[asset["name"]]
        return True

    if is_eod_squareoff_window(asset["market"]):
        msg = (
            f"⏰ <b>EOD INTRADAY SQUARE-OFF — {html.escape(asset['name'])} ({side})</b>{contract_line}\n"
            f"• <b>Exit Spot Price:</b> {cur}{close:.2f} (Entry: {cur}{trade['entry']:.2f}) | 🕒 {now_str}\n"
            f"📌 <i>No overnight carry — intraday position closed cleanly.</i>"
        )
        send_telegram_alert(msg, reply_to_message_id=reply_id)
        del open_trades[asset["name"]]
        return True

    return False


# =============================================================================
# Telegram Alert Formatting & Delivery
# =============================================================================
MARKET_LABELS = {
    "IN_EQUITY": "🇮🇳 Indian Equity / Index",
    "COMMODITY": "🛢️ Commodity Futures",
    "US_EQUITY": "🇺🇸 US Equity / ETF",
}


def _format_option_block(opt: dict | None, asset: dict, signal_type: str, spot: float) -> str:
    if opt:
        ocur = html.escape(opt["currency"])
        iv_part = f" | <b>IV:</b> {opt['iv_pct']}%" if opt.get("iv_pct") else ""
        note_line = f"• <i>{html.escape(opt['note'])}</i>\n" if opt.get("note") else ""
        return (
            f"⚡ <b>Best Option Strike ({html.escape(opt['chain_source'])}):</b>\n"
            f"• <b>Contract:</b> <code>{html.escape(opt['contract'])}</code> | <b>Expiry:</b> {html.escape(opt['expiry'])} ({opt['dte']} DTE)\n"
            f"• <b>Option Entry:</b> {ocur}{opt['opt_entry']:.2f} | <b>Delta:</b> {opt['delta_display']:+.2f}{iv_part} | <b>OI:</b> {html.escape(opt['oi_str'])}\n"
            f"• <b>Option SL:</b> {ocur}{opt['opt_sl']:.2f} <i>(-{opt['opt_sl_pct']:.1f}%)</i>\n"
            f"• <b>Option Target 1:</b> {ocur}{opt['opt_tp1']:.2f} <i>(+{opt['opt_tp1_pct']:.1f}% | R:R 1:{opt['opt_rr1']})</i>\n"
            f"• <b>Option Target 2:</b> {ocur}{opt['opt_tp2']:.2f} <i>(+{opt['opt_tp2_pct']:.1f}% | R:R 1:{opt['opt_rr2']})</i>\n"
            f"{note_line}\n"
        )

    step = asset.get("strike_step")
    if step:
        atm = round(spot / step) * step
        side = "CE" if signal_type == "BUY" else "PE"
        return (
            f"⚡ <b>Suggested Option Strike (Chain Offline — ATM Estimate):</b>\n"
            f"• <b>Contract:</b> <code>{html.escape(asset['name'])} {_format_strike_num(atm)} {side}</code> (Nearest Expiry)\n"
            f"• <i>Live liquid option quote unavailable; verify bid-ask spread on broker terminal.</i>\n\n"
        )
    return ""


def format_telegram_html(sig: dict, asset: dict, opt: dict | None = None) -> str:
    icon = "🟢" if sig["signal"] == "BUY" else "🔴"
    cur = html.escape(sig["currency"])
    mkt = MARKET_LABELS.get(sig["market"], sig["market"])
    tfs_str = " + ".join(sig.get("timeframes") or [sig["interval"]])
    vol_str = f" | Vol={sig['vol_ratio']}×" if sig.get("vol_ratio") else ""
    opt_block = _format_option_block(opt, asset, sig["signal"], sig["entry"])
    return (
        f"🚨 <b>{icon} {sig['signal']} CALL [{html.escape(tfs_str)}] — {html.escape(sig['name'])}</b> 🚨\n"
        f"🏅 <b>Setup Grade:</b> {html.escape(sig.get('grade', 'A'))} | <b>15m Trend:</b> {html.escape(sig.get('htf_bias', 'N/A'))}\n"
        f"🏷️ <b>Market:</b> {mkt}\n"
        f"📡 <b>Feed:</b> {html.escape(sig['data_source'])} | 🕒 {html.escape(sig['timestamp_ist'])}\n\n"
        f"{opt_block}"
        f"📈 <b>Underlying Spot Levels (ATR-Based):</b>\n"
        f"• <b>Spot Entry:</b> {cur}{sig['entry']:.2f}\n"
        f"• <b>Spot SL:</b> {cur}{sig['sl']:.2f} <i>(1.5× ATR | Risk: {sig['risk_pct']:.2f}%)</i>\n"
        f"• <b>Spot Target 1:</b> {cur}{sig['tp1']:.2f} <i>(R:R 1:{sig['rr_tp1']})</i>\n"
        f"• <b>Spot Target 2:</b> {cur}{sig['tp2']:.2f} <i>(R:R 1:{sig['rr_tp2']})</i>\n\n"
        f"📊 <b>Confluence:</b> EMA21/50/200 aligned | RSI(14)={sig['rsi']} | ADX(14)={sig['adx']}{vol_str}\n"
        f"🔔 <i>Live T1 / T2 / SL updates will be posted as replies to this message.</i>\n\n"
        f"⚠️ <i>Educational &amp; research alert only. Not SEBI/SEC-registered investment advice. Manage position sizing responsibly.</i>"
    )


def format_test_telegram_html(
    asset: dict,
    df: pd.DataFrame,
    data_source: str,
    tf: str,
    opt: dict | None = None,
) -> str:
    bar = df.iloc[-1]
    bar_ts = df.index[-1]
    close, atr, rsi, adx = float(bar["close"]), float(bar["atr"]), float(bar["rsi"]), float(bar["adx"])
    risk = ATR_SL_MULT * atr
    cur = html.escape(asset["currency"])
    risk_pct = (risk / close) * 100.0 if close > 0 else 0.0
    opt_block = _format_option_block(opt, asset, "BUY", close)
    tf_list = ", ".join(TIMEFRAMES)
    return (
        f"🧪 <b>SYSTEM CHECK — {html.escape(asset['name'])} (Premium Bot Verified)</b> 🧪\n"
        f"📡 <b>Feed:</b> {html.escape(data_source)} | ⏱ <b>Sample TF:</b> {html.escape(tf)} | 🕒 {html.escape(bar_ts.strftime('%Y-%m-%d %H:%M IST'))}\n"
        f"🧭 <b>Timeframes:</b> {html.escape(tf_list)} (15m HTF Aligned + Auto-Merge)\n"
        f"🛡️ <b>Guardrails:</b> {SIGNAL_COOLDOWN_MINUTES}m Cooldown | Max Spread {int(MAX_BID_ASK_SPREAD_PCT*100)}% | Live T1/T2/SL Tracking\n\n"
        f"{opt_block}"
        f"📈 <b>Sample Underlying Spot Levels ({html.escape(tf)}):</b>\n"
        f"• <b>Close:</b> {cur}{close:.2f} | <b>SL:</b> {cur}{close - risk:.2f} ({risk_pct:.2f}%)\n"
        f"• <b>TP1:</b> {cur}{close + risk * RR_TP1:.2f} | <b>TP2:</b> {cur}{close + risk * RR_TP2:.2f}\n"
        f"📊 <b>Indicators:</b> RSI(14)={rsi:.1f} | ADX(14)={adx:.1f} | ATR(14)={atr:.2f}\n"
        f"⚠️ <i>System test message only — NOT a live trade signal.</i>"
    )


def send_telegram_alert(
    message_html: str,
    *,
    reply_to_message_id: int | None = None,
    chat_id_override: str | None = None,
) -> int | None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = (chat_id_override or os.getenv("TELEGRAM_CHAT_ID", "")).strip()
    if not token or not chat_id:
        raise RuntimeError("Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID environment variable.")

    payload: dict = {
        "chat_id": chat_id,
        "text": message_html,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    if reply_to_message_id:
        payload["reply_to_message_id"] = reply_to_message_id
        payload["allow_sending_without_reply"] = True

    resp = _request_with_retry(
        "POST",
        f"https://api.telegram.org/bot{token}/sendMessage",
        json_body=payload,
        timeout=15,
    )
    resp.raise_for_status()
    data = resp.json()
    if not data.get("ok"):
        raise RuntimeError(f"Telegram API error: {data}")
    return (data.get("result") or {}).get("message_id")


def _merge_multi_tf_signals(signals: list[dict]) -> dict:
    """When multiple timeframes fire the same direction on one cycle, merge into 1 clean alert."""
    # Prefer the highest timeframe's ATR/SL/TP levels (cleaner structure, less noise)
    primary = max(signals, key=lambda s: TF_PRIORITY.get(s["interval"], 0))
    merged = dict(primary)
    merged["timeframes"] = sorted({s["interval"] for s in signals}, key=lambda t: TF_PRIORITY.get(t, 0))
    if len(merged["timeframes"]) >= 2:
        merged["grade"] = "A+ (Multi-TF Confluence)"
    return merged


def scan_once(state: dict, ignore_hours: bool = False) -> bool:
    """Scan open markets across 1m/3m/5m/15m, track open trades, and send merged high-trust calls."""
    changed = False
    active_assets = [a for a in WATCHLIST if ignore_hours or is_market_open(a["market"])]
    if not active_assets:
        print("All markets (India, Commodities, US) are currently closed.")
        return False

    last_signals = state.setdefault("last_signals", {})
    open_trades = state.setdefault("open_trades", {})

    for asset in active_assets:
        try:
            tf_data = fetch_multi_tf_ohlcv(asset, TIMEFRAMES, state=state)
            if not tf_data:
                continue

            # 1. Update any open trade lifecycle (T1 / T2 / SL / EOD) using fastest available closed bar
            fastest_tf = "1m" if "1m" in tf_data else next(iter(tf_data))
            if check_open_trade_lifecycle(asset, tf_data[fastest_tf][0], state):
                changed = True

            # 2. Compute 15m HTF bias for higher-trust filtering
            htf_bias = None
            if "15m" in tf_data:
                htf_enriched = compute_indicators(tf_data["15m"][0])
                htf_bias = get_htf_bias(htf_enriched)

            # 3. Evaluate all configured timeframes and collect fresh, non-duplicate signals
            triggered: list[dict] = []
            for tf in TIMEFRAMES:
                if tf not in tf_data:
                    continue
                raw_df, src = tf_data[tf]
                enriched = compute_indicators(raw_df)
                sig = evaluate_closed_candle(
                    asset,
                    enriched,
                    src,
                    tf,
                    htf_bias=htf_bias,
                    ignore_freshness=ignore_hours,
                )
                if not sig:
                    continue
                if last_signals.get(sig["state_key"]) == sig["signature"]:
                    print(f"[{asset['name']} | {tf}] Duplicate signal suppressed.")
                    continue
                triggered.append(sig)

            if not triggered:
                continue

            # Group by direction (if conflicting directions somehow appear, skip both to protect members)
            directions = {s["signal"] for s in triggered}
            if len(directions) > 1:
                print(f"[{asset['name']}] Conflicting signals across timeframes — skipped for safety.")
                continue

            merged_sig = _merge_multi_tf_signals(triggered)
            direction_str = merged_sig["signal"]

            # Skip if this asset already has an open trade in the same direction or is on cooldown
            existing_trade = open_trades.get(asset["name"])
            if existing_trade and existing_trade.get("signal") == direction_str:
                print(f"[{asset['name']}] Already tracking an open {direction_str} trade — suppressed.")
                continue
            if is_on_cooldown(state, asset["name"], direction_str):
                print(f"[{asset['name']}] On {SIGNAL_COOLDOWN_MINUTES}m cooldown for {direction_str} — suppressed.")
                continue

            opt = select_best_option(
                asset,
                direction_str,
                merged_sig["entry"],
                merged_sig["risk_points"],
                merged_sig["risk_pct"],
            )
            msg_id = send_telegram_alert(format_telegram_html(merged_sig, asset, opt))

            for s in triggered:
                last_signals[s["state_key"]] = s["signature"]
            mark_cooldown(state, asset["name"], direction_str)
            open_trades[asset["name"]] = {
                "signal": direction_str,
                "entry": merged_sig["entry"],
                "sl": merged_sig["sl"],
                "tp1": merged_sig["tp1"],
                "tp2": merged_sig["tp2"],
                "rr_tp1": merged_sig["rr_tp1"],
                "rr_tp2": merged_sig["rr_tp2"],
                "currency": merged_sig["currency"],
                "contract": opt["contract"] if opt else "",
                "message_id": msg_id,
                "tp1_hit": False,
                "opened_at": datetime.now(IST).isoformat(),
            }
            changed = True
            tfs_label = "+".join(merged_sig["timeframes"])
            opt_info = f" | Strike: {opt['contract']} @ {opt['opt_entry']}" if opt else ""
            print(f"[{asset['name']} | {tfs_label}] Sent {direction_str} ({merged_sig['grade']}){opt_info}.")
        except Exception as exc:
            print(f"[{asset['name']}] Error: {exc}", file=sys.stderr)
    return changed


def main() -> None:
    load_local_env()
    parser = argparse.ArgumentParser(description="Reliable Multi-Asset, Multi-TF Options Signal Bot.")
    parser.add_argument("--ignore-hours", action="store_true", help="Scan all markets even when closed.")
    parser.add_argument("--test-alert", action="store_true", help="Send one live-data system check alert to Telegram.")
    parser.add_argument(
        "--loop-minutes",
        type=int,
        default=int(os.getenv("BOT_LOOP_MINUTES", "1")),
        help="Number of 1-minute scan cycles to run per invocation (use 5 inside 5m GitHub Actions cron).",
    )
    args = parser.parse_args()

    send_test = args.test_alert or os.getenv("SEND_TEST_ALERT", "false").strip().lower() == "true"
    ignore_hours = send_test or args.ignore_hours or os.getenv("IGNORE_MARKET_HOURS", "false").strip().lower() == "true"
    state = load_bot_state()

    if send_test:
        first_asset = WATCHLIST[0]
        sample_tf = "5m" if "5m" in TIMEFRAMES else TIMEFRAMES[0]
        tf_data = fetch_multi_tf_ohlcv(first_asset, [sample_tf], state=state)
        if sample_tf not in tf_data:
            raise RuntimeError(f"Could not fetch {sample_tf} candles for {first_asset['name']}.")
        raw_df, src = tf_data[sample_tf]
        enriched = compute_indicators(raw_df)
        bar = enriched.iloc[-1]
        close, atr = float(bar["close"]), float(bar["atr"])
        risk = ATR_SL_MULT * atr
        risk_pct = (risk / close) * 100.0 if close > 0 else 0.0
        opt = select_best_option(first_asset, "BUY", close, risk, risk_pct)
        send_telegram_alert(format_test_telegram_html(first_asset, enriched, src, sample_tf, opt))
        print(f"Sent SYSTEM CHECK Telegram alert for {first_asset['name']} ({sample_tf}) via {src}.")
        return

    cycles = max(1, args.loop_minutes)
    any_changed = False

    for cycle in range(1, cycles + 1):
        started = time.monotonic()
        print(
            f"--- Scan cycle {cycle}/{cycles} | TFs={','.join(TIMEFRAMES)} "
            f"({datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S IST')}) ---"
        )
        if scan_once(state, ignore_hours=ignore_hours):
            save_bot_state(state)
            any_changed = True
        if cycle < cycles:
            elapsed = time.monotonic() - started
            sleep_sec = max(5.0, 60.0 - elapsed)
            time.sleep(sleep_sec)

    if any_changed:
        save_bot_state(state)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Bot error: {exc}", file=sys.stderr)
        sys.exit(1)
