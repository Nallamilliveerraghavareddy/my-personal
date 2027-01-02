"""Non-repainting quantitative indicators and price-action detectors."""

from __future__ import annotations

import math
from typing import Literal
import numpy as np
import pandas as pd

from agent.models import KeyLevels, TrendDirection


def compute_ema(series: pd.Series, span: int) -> pd.Series:
    """Compute exponential moving average using closed-candle values."""
    return series.ewm(span=span, adjust=False).mean()


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Compute Wilder-smoothed RSI(14)."""
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Compute Average True Range (Wilder smoothing)."""
    high = df["High"]
    low = df["Low"]
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, min_periods=min(period, len(df)), adjust=False).mean()


def compute_key_levels(
    daily_df: pd.DataFrame,
    intraday_df: pd.DataFrame,
    round_step: int = 100,
) -> KeyLevels:
    """Compute PDH, PDL, PDC, CPR, recent swing highs/lows, and round numbers."""
    # Select the previous completed trading day (never 2 days ago when daily_df omits today)
    latest_intraday_day = str(intraday_df.index[-1])[:10] if len(intraday_df) else ""
    latest_daily_day = str(daily_df.index[-1])[:10] if len(daily_df) else ""
    if len(daily_df) >= 2 and latest_daily_day == latest_intraday_day:
        prev_day = daily_df.iloc[-2]
    else:
        prev_day = daily_df.iloc[-1]

    pdh = float(prev_day["High"])
    pdl = float(prev_day["Low"])
    pdc = float(prev_day["Close"])

    pivot = (pdh + pdl + pdc) / 3.0
    bc = (pdh + pdl) / 2.0
    tc = (pivot - bc) + pivot
    cpr_bc, cpr_tc = min(bc, tc), max(bc, tc)
    cpr_width_pct = ((cpr_tc - cpr_bc) / pivot) * 100.0 if pivot else 0.0

    lookback = intraday_df.tail(min(30, len(intraday_df)))
    swing_high = float(lookback["High"].max())
    swing_low = float(lookback["Low"].min())

    last_close = float(intraday_df["Close"].iloc[-1])
    nearest_round_below = math.floor(last_close / round_step) * round_step
    nearest_round_above = math.ceil(last_close / round_step) * round_step
    if nearest_round_above == nearest_round_below:
        nearest_round_above += round_step

    return KeyLevels(
        pdh=round(pdh, 2),
        pdl=round(pdl, 2),
        pdc=round(pdc, 2),
        cpr_pivot=round(pivot, 2),
        cpr_bc=round(cpr_bc, 2),
        cpr_tc=round(cpr_tc, 2),
        cpr_width_pct=round(cpr_width_pct, 3),
        swing_high=round(swing_high, 2),
        swing_low=round(swing_low, 2),
        nearest_round_above=float(nearest_round_above),
        nearest_round_below=float(nearest_round_below),
    )


def detect_htf_trend(htf_df: pd.DataFrame) -> tuple[TrendDirection, float, float]:
    """Identify primary higher-timeframe trend using 20/50 EMA alignment & structure."""
    close = htf_df["Close"]
    ema_fast = compute_ema(close, span=min(20, max(5, len(close) // 3)))
    ema_slow = compute_ema(close, span=min(50, max(10, len(close) // 2)))

    last_close = float(close.iloc[-1])
    fast_val = float(ema_fast.iloc[-1])
    slow_val = float(ema_slow.iloc[-1])
    sep_pct = abs(fast_val - slow_val) / last_close * 100.0 if last_close else 0.0

    # Require meaningful EMA separation (> 0.08%) and price alignment to call a trend
    if fast_val > slow_val and last_close > fast_val and sep_pct >= 0.08:
        trend: TrendDirection = "Bullish"
    elif fast_val < slow_val and last_close < fast_val and sep_pct >= 0.08:
        trend = "Bearish"
    else:
        trend = "Sideways"

    return trend, round(fast_val, 2), round(slow_val, 2)


def detect_rsi_divergence(
    df: pd.DataFrame, rsi: pd.Series, lookback: int = 12
) -> Literal["bullish", "bearish", "none"]:
    """Detect simple swing price/RSI divergence over recent closed candles."""
    if len(df) < lookback + 4:
        return "none"

    window_close = df["Close"].iloc[-lookback:]
    window_rsi = rsi.iloc[-lookback:]

    mid = lookback // 2
    first_half_low = window_close.iloc[:mid].min()
    second_half_low = window_close.iloc[mid:].min()
    first_half_rsi_low = window_rsi.iloc[:mid].min()
    second_half_rsi_low = window_rsi.iloc[mid:].min()

    if second_half_low < first_half_low and second_half_rsi_low > first_half_rsi_low + 2.0:
        return "bullish"

    first_half_high = window_close.iloc[:mid].max()
    second_half_high = window_close.iloc[mid:].max()
    first_half_rsi_high = window_rsi.iloc[:mid].max()
    second_half_rsi_high = window_rsi.iloc[mid:].max()

    if second_half_high > first_half_high and second_half_rsi_high < first_half_rsi_high - 2.0:
        return "bearish"

    return "none"


def detect_price_action_pattern(df: pd.DataFrame, key_levels: KeyLevels) -> str:
    """Identify closed-candle price action confirmation on the latest bar."""
    if len(df) < 3:
        return "Insufficient bars"

    curr = df.iloc[-1]
    prev = df.iloc[-2]
    body = float(curr["Close"] - curr["Open"])
    abs_body = abs(body)
    candle_range = max(float(curr["High"] - curr["Low"]), 1e-6)
    upper_wick = float(curr["High"] - max(curr["Open"], curr["Close"]))
    lower_wick = float(min(curr["Open"], curr["Close"]) - curr["Low"])

    prev_body = float(prev["Close"] - prev["Open"])

    # Engulfing checks
    if body > 0 and prev_body < 0 and curr["Close"] > prev["Open"] and curr["Open"] <= prev["Close"]:
        return "Bullish Engulfing"
    if body < 0 and prev_body > 0 and curr["Close"] < prev["Open"] and curr["Open"] >= prev["Close"]:
        return "Bearish Engulfing"

    # Breakout & close above PDH / below PDL
    if curr["Close"] > key_levels.pdh and prev["Close"] <= key_levels.pdh:
        return "PDH Breakout Close"
    if curr["Close"] < key_levels.pdl and prev["Close"] >= key_levels.pdl:
        return "PDL Breakdown Close"

    # Rejection wicks
    if lower_wick >= 2.0 * max(abs_body, candle_range * 0.1) and lower_wick / candle_range >= 0.5:
        return "Bullish Lower-Wick Rejection"
    if upper_wick >= 2.0 * max(abs_body, candle_range * 0.1) and upper_wick / candle_range >= 0.5:
        return "Bearish Upper-Wick Rejection"

    # Strong momentum bar
    if abs_body / candle_range >= 0.65:
        return "Strong Bullish Momentum Bar" if body > 0 else "Strong Bearish Momentum Bar"

    return "Indecisive / Inside Consolidation"


def detect_trap_and_chop(
    df: pd.DataFrame,
    ema_9: pd.Series,
    ema_21: pd.Series,
    atr: pd.Series,
    key_levels: KeyLevels,
    volume_ratio: float,
) -> tuple[bool, str, bool, str]:
    """Filter out liquidity sweeps (bull/bear traps) and low-volume choppy ranges."""
    curr = df.iloc[-1]
    candle_range = max(float(curr["High"] - curr["Low"]), 1e-6)
    upper_wick = float(curr["High"] - max(curr["Open"], curr["Close"]))
    lower_wick = float(min(curr["Open"], curr["Close"]) - curr["Low"])

    trap_detected = False
    trap_reason = "No liquidity sweep or fakeout detected on the latest closed candle."

    # Bull trap: wicked above PDH or swing high, closed back below with heavy upper wick
    if curr["High"] > key_levels.pdh and curr["Close"] < key_levels.pdh and upper_wick / candle_range >= 0.45:
        trap_detected = True
        trap_reason = f"Potential Bull Trap: price swept above PDH ({key_levels.pdh:,.2f}) but closed back below with a {upper_wick/candle_range:.0%} upper rejection wick."
    # Bear trap: wicked below PDL, closed back above with heavy lower wick
    elif curr["Low"] < key_levels.pdl and curr["Close"] > key_levels.pdl and lower_wick / candle_range >= 0.45:
        trap_detected = True
        trap_reason = f"Potential Bear Trap: price swept below PDL ({key_levels.pdl:,.2f}) but closed back above with a {lower_wick/candle_range:.0%} lower rejection wick."

    # Chop check: narrow EMA spread, multiple recent crossovers, or weak ATR + volume
    recent_diff = (ema_9.tail(10) - ema_21.tail(10)).to_numpy()
    sign_flips = int(np.sum(np.diff(np.sign(recent_diff)) != 0))
    atr_mean = float(atr.tail(20).mean()) if len(atr) >= 5 else float(atr.iloc[-1])
    atr_ratio = float(atr.iloc[-1]) / atr_mean if atr_mean > 0 else 1.0
    ema_spread_pct = abs(float(ema_9.iloc[-1] - ema_21.iloc[-1])) / float(curr["Close"]) * 100.0

    chop_detected = False
    chop_reason = "Clean directional expansion with acceptable intraday volatility."

    if sign_flips >= 3 or (ema_spread_pct < 0.03 and atr_ratio < 0.85):
        chop_detected = True
        chop_reason = (
            f"Range-bound chop detected ({sign_flips} EMA crossovers in last 10 bars, "
            f"EMA spread {ema_spread_pct:.3f}%, ATR ratio {atr_ratio:.2f}x)."
        )
    elif volume_ratio < 0.65 and atr_ratio < 0.8:
        chop_detected = True
        chop_reason = (
            f"Low-volume consolidation (volume {volume_ratio:.2f}x avg, ATR {atr_ratio:.2f}x avg)—"
            "high risk of mid-day whipsaw."
        )

    return trap_detected, trap_reason, chop_detected, chop_reason
