"""Market data loaders: Yahoo Finance live feeds, CSV files, and synthetic demo data."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd

from agent.models import IndexSpec, SUPPORTED_INDICES


TIMEFRAME_TO_YF: dict[str, tuple[str, str]] = {
    "1m": ("1m", "2d"),
    "3m": ("5m", "5d"),   # yfinance doesn't natively support 3m; use 5m
    "5m": ("5m", "5d"),
    "15m": ("15m", "15d"),
    "1h": ("60m", "30d"),
    "1d": ("1d", "60d"),
}


@dataclass
class MarketBundle:
    """OHLCV bundle across intraday, higher-timeframe, and daily bars."""

    spec: IndexSpec
    timeframe: str
    intraday_df: pd.DataFrame
    htf_df: pd.DataFrame
    daily_df: pd.DataFrame
    vix: Optional[float] = None


def resolve_index_spec(index_name: str) -> IndexSpec:
    """Resolve a user-supplied index or F&O stock alias (e.g. 'Nifty 50', 'BANKNIFTY', 'RELIANCE')."""
    normalized = index_name.upper().replace(" ", "").replace("_", "").replace("-", "")
    aliases = {
        "NIFTY": "NIFTY50",
        "NIFTY50": "NIFTY50",
        "^NSEI": "NIFTY50",
        "BANKNIFTY": "BANKNIFTY",
        "NIFTYBANK": "BANKNIFTY",
        "^NSEBANK": "BANKNIFTY",
        "SP500": "S&P500",
        "S&P500": "S&P500",
        "SPX": "SPX",
        "^GSPC": "S&P500",
        "FINNIFTY": "FINNIFTY",
        "MIDCPNIFTY": "MIDCPNIFTY",
        "MIDCAPNIFTY": "MIDCPNIFTY",
        "SENSEX": "SENSEX",
        "BSESENSEX": "SENSEX",
        "BANKEX": "BANKEX",
        "BSEBANKEX": "BANKEX",
        "RELIANCEINDUSTRIES": "RELIANCE",
        "HDFC": "HDFCBANK",
        "ICICI": "ICICIBANK",
        "INFOSYS": "INFY",
        "SBI": "SBIN",
        "LARSEN": "LT",
        "AIRTEL": "BHARTIARTL",
        "MAHINDRA": "M&M",
    }
    key = aliases.get(normalized, normalized)
    if key in SUPPORTED_INDICES:
        return SUPPORTED_INDICES[key]

    return IndexSpec(
        key=normalized,
        display_name=index_name,
        ticker=index_name,
        vix_ticker="^INDIAVIX" if ".NS" in index_name.upper() else "^VIX",
        strike_step=50,
        round_level_step=100,
    )


def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure standard OHLCV columns with clean float values and no empty rows."""
    if df is None or df.empty:
        raise ValueError("Received empty OHLCV dataset.")

    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [c[0] for c in out.columns]

    rename_map = {}
    for col in out.columns:
        low = str(col).strip().lower()
        if low in ("open", "o"):
            rename_map[col] = "Open"
        elif low in ("high", "h"):
            rename_map[col] = "High"
        elif low in ("low", "l"):
            rename_map[col] = "Low"
        elif low in ("close", "c", "adj close"):
            if "Close" not in rename_map.values():
                rename_map[col] = "Close"
        elif low in ("volume", "vol", "v"):
            rename_map[col] = "Volume"
    out = out.rename(columns=rename_map)

    required = ["Open", "High", "Low", "Close"]
    missing = [c for c in required if c not in out.columns]
    if missing:
        raise ValueError(f"OHLCV dataset missing required columns: {missing}")

    if "Volume" not in out.columns:
        out["Volume"] = 1000.0

    out = out[["Open", "High", "Low", "Close", "Volume"]].dropna()
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna()

    if len(out) < 25:
        raise ValueError(f"Need at least 25 closed candles for reliable indicator calculation (got {len(out)}).")
    return out


def _aggregate_bars(df: pd.DataFrame, group_size: int) -> pd.DataFrame:
    """Aggregate consecutive OHLCV bars into higher-timeframe candles."""
    if len(df) < group_size * 5:
        return df.copy()
    groups = np.arange(len(df)) // group_size
    grouped = df.groupby(groups, sort=True)
    agg = pd.DataFrame(
        {
            "Open": grouped["Open"].first(),
            "High": grouped["High"].max(),
            "Low": grouped["Low"].min(),
            "Close": grouped["Close"].last(),
            "Volume": grouped["Volume"].sum(),
        }
    )
    agg.index = [str(df.index[min((g + 1) * group_size - 1, len(df) - 1)]) for g in agg.index]
    return agg


def fetch_live_market_data(index_name: str, timeframe: str = "5m") -> MarketBundle:
    """Fetch live intraday, higher-timeframe, daily, and VIX data via yfinance."""
    import yfinance as yf

    spec = resolve_index_spec(index_name)
    tf_key = timeframe.lower()
    yf_interval, yf_period = TIMEFRAME_TO_YF.get(tf_key, ("5m", "5d"))

    ticker = yf.Ticker(spec.ticker)
    intraday_raw = ticker.history(period=yf_period, interval=yf_interval)
    htf_interval = "15m" if yf_interval in ("1m", "5m") else "60m"
    htf_raw = ticker.history(period="15d", interval=htf_interval)
    daily_raw = ticker.history(period="30d", interval="1d")

    intraday_df = _normalize_ohlcv(intraday_raw)
    htf_df = _normalize_ohlcv(htf_raw) if not htf_raw.empty else intraday_df
    daily_df = _normalize_ohlcv(daily_raw) if not daily_raw.empty else intraday_df

    vix_val: Optional[float] = None
    try:
        vix_hist = yf.Ticker(spec.vix_ticker).history(period="5d", interval="1d")
        if not vix_hist.empty:
            vix_val = round(float(vix_hist["Close"].iloc[-1]), 2)
    except Exception:
        vix_val = None

    return MarketBundle(
        spec=spec,
        timeframe=timeframe,
        intraday_df=intraday_df,
        htf_df=htf_df,
        daily_df=daily_df,
        vix=vix_val,
    )


def load_csv_market_data(
    csv_path: str | Path,
    index_name: str = "NIFTY50",
    timeframe: str = "5m",
    vix: Optional[float] = None,
) -> MarketBundle:
    """Load intraday OHLCV data from a local CSV file and derive HTF & daily bars."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")

    raw = pd.read_csv(path)
    for dt_col in ("Datetime", "Date", "Timestamp", "datetime", "date", "timestamp"):
        if dt_col in raw.columns:
            raw = raw.set_index(raw[dt_col].astype(str))
            break

    intraday_df = _normalize_ohlcv(raw)
    htf_df = _aggregate_bars(intraday_df, group_size=3)
    if len(htf_df) < 25:
        htf_df = intraday_df.copy()

    daily_df = _aggregate_bars(intraday_df, group_size=max(20, len(intraday_df) // 3))
    if len(daily_df) < 2:
        daily_df = intraday_df.copy()

    return MarketBundle(
        spec=resolve_index_spec(index_name),
        timeframe=timeframe,
        intraday_df=intraday_df,
        htf_df=htf_df,
        daily_df=daily_df,
        vix=vix,
    )


def generate_demo_bundle(
    index_name: str = "NIFTY50",
    timeframe: str = "5m",
    scenario: str = "bullish",
) -> MarketBundle:
    """Build deterministic synthetic OHLCV datasets for offline testing & demos."""
    spec = resolve_index_spec(index_name)
    base_price = 24500.0 if spec.key == "NIFTY50" else (52000.0 if spec.key == "BANKNIFTY" else 5900.0)
    step = base_price * 0.0005

    rng = np.random.default_rng(42)
    start_dt = datetime(2026, 12, 29, 9, 15)
    idx = [(start_dt + timedelta(minutes=5 * i)).strftime("%Y-%m-%d %H:%M") for i in range(80)]

    if scenario == "bullish":
        # Realistic trend with healthy pullbacks (keeps RSI in ~58-68 sweet spot)
        drift = np.linspace(0, 36 * step, 80)
        pullbacks = np.sin(np.linspace(0, 6 * np.pi, 80)) * (step * 4.0)
        noise = rng.normal(0, step * 0.4, 80)
        closes = base_price + drift + pullbacks + noise
        peak = closes[-6]
        closes[-5] = peak - step * 1.4
        closes[-4] = peak - step * 2.4
        closes[-3] = peak - step * 1.7
        closes[-2] = peak - step * 0.5
        closes[-1] = peak + step * 1.5
        volumes = rng.integers(120_000, 180_000, size=80).astype(float)
        volumes[-1] = 310_000.0
        vix_val = 13.8
    elif scenario == "bearish":
        drift = np.linspace(0, -36 * step, 80)
        pullbacks = -np.sin(np.linspace(0, 6 * np.pi, 80)) * (step * 4.0)
        noise = -rng.normal(0, step * 0.4, 80)
        closes = base_price + drift + pullbacks + noise
        trough = closes[-6]
        closes[-5] = trough + step * 1.4
        closes[-4] = trough + step * 2.4
        closes[-3] = trough + step * 1.7
        closes[-2] = trough + step * 0.5
        closes[-1] = trough - step * 1.5
        volumes = rng.integers(120_000, 180_000, size=80).astype(float)
        volumes[-1] = 320_000.0
        vix_val = 16.4
    else:  # choppy
        wave = np.sin(np.linspace(0, 14 * np.pi, 80)) * (step * 2.2)
        noise = rng.normal(0, step * 0.35, 80)
        closes = base_price + wave + noise
        volumes = rng.integers(60_000, 110_000, size=80).astype(float)
        volumes[-5:] = 52_000.0
        vix_val = 11.2

    opens = np.concatenate([[closes[0] - step * 0.3], closes[:-1]])
    spreads = np.abs(closes - opens) + step * 0.7
    highs = np.maximum(opens, closes) + spreads * 0.35
    lows = np.minimum(opens, closes) - spreads * 0.35

    if scenario == "bullish":
        opens[-1] = closes[-2]
        highs[-1] = closes[-1] + step * 0.25
        lows[-1] = opens[-1] - step * 0.25
    elif scenario == "bearish":
        opens[-1] = closes[-2]
        highs[-1] = opens[-1] + step * 0.25
        lows[-1] = closes[-1] - step * 0.25

    intraday_df = pd.DataFrame(
        {"Open": opens, "High": highs, "Low": lows, "Close": closes, "Volume": volumes},
        index=idx,
    )

    htf_df = _aggregate_bars(intraday_df, group_size=3)
    if len(htf_df) < 25:
        htf_df = intraday_df.copy()

    prev_close = base_price + (12 * step if scenario == "bullish" else (-12 * step if scenario == "bearish" else 0.0))
    daily_idx = ["2026-12-25", "2026-12-26", "2026-12-29"]
    daily_df = pd.DataFrame(
        {
            "Open": [base_price - 15 * step, prev_close - 14 * step, opens[0]],
            "High": [base_price + 18 * step, prev_close + 16 * step, float(highs.max())],
            "Low": [base_price - 22 * step, prev_close - 24 * step, float(lows.min())],
            "Close": [base_price + 5 * step, prev_close, float(closes[-1])],
            "Volume": [12_000_000.0, 14_500_000.0, float(volumes.sum())],
        },
        index=daily_idx,
    )

    return MarketBundle(
        spec=spec,
        timeframe=timeframe,
        intraday_df=intraday_df,
        htf_df=htf_df,
        daily_df=daily_df,
        vix=vix_val,
    )
