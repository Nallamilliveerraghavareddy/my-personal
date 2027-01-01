"""Standalone AI Market Research & Telegram Trade Alert Bot for Indian Markets (NSE/BSE).

Zero dependency on indicator_lab. Fetches live 5m OHLCV candles (Upstox v3 / Yahoo Finance /
Angel One & Zerodha placeholders), computes 9 EMA, 21 EMA, intraday VWAP, RSI(14), ATR(14),
and recent news headlines, analyzes via local Ollama / Gemini / OpenAI / deterministic rules,
persists 30-minute deduplication state across GitHub Actions cron runs, and broadcasts valid
alerts to Telegram using python-telegram-bot.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from dotenv import load_dotenv
from telegram import Bot
from telegram.constants import ParseMode
from telegram.error import TelegramError

# ---------------------------------------------------------------------------
# Configuration & Logging
# ---------------------------------------------------------------------------
IST = ZoneInfo("Asia/Kolkata")
APP_ROOT = Path(__file__).resolve().parent
load_dotenv(APP_ROOT / ".env")
load_dotenv(APP_ROOT.parent / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("ai_market_alert_bot")

WATCHLIST: list[dict[str, str]] = [
    {"name": "NIFTY 50", "yf_symbol": "^NSEI", "upstox_key": "NSE_INDEX|Nifty 50", "segment": "Index / Options"},
    {"name": "RELIANCE", "yf_symbol": "RELIANCE.NS", "upstox_key": "NSE_EQ|INE002A01018", "segment": "Cash Equity / Futures"},
    {"name": "HDFCBANK", "yf_symbol": "HDFCBANK.NS", "upstox_key": "NSE_EQ|INE040A01034", "segment": "Cash Equity / Futures"},
    {"name": "ICICIBANK", "yf_symbol": "ICICIBANK.NS", "upstox_key": "NSE_EQ|INE090A01021", "segment": "Cash Equity / Futures"},
    {"name": "INFY", "yf_symbol": "INFY.NS", "upstox_key": "NSE_EQ|INE009A01021", "segment": "Cash Equity / Futures"},
    {"name": "TCS", "yf_symbol": "TCS.NS", "upstox_key": "NSE_EQ|INE467B01029", "segment": "Cash Equity / Futures"},
]

SCAN_INTERVAL_SECONDS = int(os.getenv("AI_BOT_SCAN_INTERVAL_SEC", "300"))
DEDUP_COOLDOWN_MINUTES = int(os.getenv("AI_BOT_DEDUP_MINUTES", "30"))
DATA_PROVIDER = os.getenv("MARKET_DATA_PROVIDER", "auto").strip().lower()
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()

SYSTEM_PROMPT = """Role: You are an expert quantitative analyst and institutional equity/derivatives trader specializing in Indian markets (NSE/BSE). Your job is to analyze live market data, technical indicators, and news sentiment provided in the user input, and generate high-probability, risk-managed trade alerts for Telegram.

Strict Rules for Accuracy & Trap Filtering:
1. No Hallucinations: Base your analysis ONLY on the live price, volume, indicator, and news data provided in the prompt. Never guess current prices.
2. Trend & Volatility Filter: Do NOT generate a trade signal if the market is in a tight sideways range, if volume is below the 20-period average, or if a major news event/RBI policy is minutes away. Instead, output "NO_TRADE" so the bot stays silent.
3. Confluence Requirement: Only issue a BUY or SELL call when at least 3 technical factors align (e.g., Price > VWAP, 9 EMA > 21 EMA, RSI between 55-70, and high volume breakout).
4. Mandatory Risk Management: Every valid trade call MUST include an exact Entry Zone, a strict Stop-Loss (based on structure/ATR), and two Targets (minimum 1:2 Risk-to-Reward ratio).
5. Educational Disclaimer: Always append a brief SEBI-compliant educational disclaimer at the bottom.

Output Format (Use clean Telegram Markdown):
If no high-probability setup exists, reply strictly with: NO_TRADE

If a valid setup exists, reply strictly in this format:

🚨 *MARKET ALERT: [INDEX OR STOCK NAME]* 🚨
*Action:* [BUY / SELL] | *Segment:* [Cash Equity / Futures / Options Strike]
*Timeframe:* [e.g., 5m Intraday / Daily Swing]

🎯 *Trade Levels:*
• *Entry Zone:* ₹[Price] - ₹[Price]
• *Stop-Loss:* ₹[Price] (Risk: [X]%)
• *Target 1:* ₹[Price]
• *Target 2:* ₹[Price]

📊 *Technical & Research Rationale:*
• *Trend & Structure:* [1 concise sentence on EMA/VWAP/Support-Resistance]
• *Momentum & Volume:* [1 concise sentence on RSI/Volume confirmation]
• *Catalyst/Sentiment:* [1 concise sentence on FII/DII data, India VIX, or stock news]

⚠️ _Disclaimer: For educational and research purposes only. Consult a SEBI-registered advisor before trading._
"""


# ---------------------------------------------------------------------------
# 1. Market Hours & Persisted Deduplication
# ---------------------------------------------------------------------------
def is_indian_market_hours(now_ist: datetime | None = None) -> bool:
    """Return True during NSE regular session: Mon-Fri, 09:15 to 15:15 IST."""
    dt = now_ist or datetime.now(IST)
    if dt.weekday() >= 5:
        return False
    hhmm = dt.hour * 100 + dt.minute
    return 915 <= hhmm <= 1515


class AlertDeduplicator:
    """Prevents duplicate alerts for the same symbol + direction within cooldown_minutes."""

    def __init__(self, cooldown_minutes: int = 30, state_file: str | Path | None = None) -> None:
        self.cooldown = timedelta(minutes=cooldown_minutes)
        self.state_file = Path(state_file) if state_file else None
        self._last_sent: dict[tuple[str, str], datetime] = {}
        self._load()

    def _load(self) -> None:
        if not self.state_file or not self.state_file.exists():
            return
        try:
            raw = json.loads(self.state_file.read_text(encoding="utf-8"))
            for k, ts_str in (raw or {}).items():
                if "|" in k:
                    sym, act = k.split("|", 1)
                    self._last_sent[(sym.upper(), act.upper())] = datetime.fromisoformat(ts_str)
        except Exception:
            pass

    def _save(self) -> None:
        if not self.state_file:
            return
        try:
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            cutoff = datetime.now(IST) - timedelta(hours=24)
            data = {
                f"{sym}|{act}": ts.isoformat()
                for (sym, act), ts in self._last_sent.items()
                if ts >= cutoff
            }
            self.state_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception:
            pass

    def is_duplicate(self, symbol: str, action: str, now: datetime | None = None) -> bool:
        now = now or datetime.now(IST)
        prev = self._last_sent.get((symbol.upper(), action.upper()))
        return prev is not None and (now - prev) < self.cooldown

    def record(self, symbol: str, action: str, now: datetime | None = None) -> None:
        now = now or datetime.now(IST)
        self._last_sent[(symbol.upper(), action.upper())] = now
        self._save()


# ---------------------------------------------------------------------------
# 2. Market Data Fetching & Technical Indicators
# ---------------------------------------------------------------------------
def fetch_candles_yfinance(yf_symbol: str, interval: str = "5m", period: str = "5d") -> pd.DataFrame:
    df = yf.download(yf_symbol, interval=interval, period=period, progress=False, auto_adjust=False)
    if df is None or df.empty:
        raise RuntimeError(f"Yahoo Finance returned empty candles for {yf_symbol}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna()
    df.index = df.index.tz_localize("UTC").tz_convert(IST) if df.index.tz is None else df.index.tz_convert(IST)
    return df


def fetch_candles_upstox(instrument_key: str, lookback_days: int = 5) -> pd.DataFrame:
    token = os.getenv("UPSTOX_ACCESS_TOKEN", "").strip()
    if not token:
        raise RuntimeError("UPSTOX_ACCESS_TOKEN is not set.")
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
    enc_key = urllib.parse.quote(instrument_key, safe="")
    today = datetime.now(IST).date()
    start, end = today - timedelta(days=lookback_days), today - timedelta(days=1)

    raw_rows: list[list[Any]] = []
    for url in (
        f"https://api.upstox.com/v3/historical-candle/{enc_key}/minutes/5/{end}/{start}",
        f"https://api.upstox.com/v3/historical-candle/intraday/{enc_key}/minutes/5",
    ):
        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()
        payload = resp.json()
        if payload.get("status") == "success":
            raw_rows.extend((payload.get("data") or {}).get("candles") or [])

    if not raw_rows:
        raise RuntimeError(f"Upstox returned no candles for {instrument_key}")
    records = [
        {
            "ts": pd.Timestamp(r[0]).tz_convert(IST),
            "open": float(r[1]),
            "high": float(r[2]),
            "low": float(r[3]),
            "close": float(r[4]),
            "volume": float(r[5]),
        }
        for r in raw_rows
    ]
    return pd.DataFrame(records).drop_duplicates(subset=["ts"]).set_index("ts").sort_index()


def fetch_candles_angel_one(symbol_token: str, exchange: str = "NSE") -> pd.DataFrame:
    """Placeholder for Angel One SmartAPI 5-minute candle fetcher."""
    raise NotImplementedError("Wire Angel One SmartAPI credentials to enable fetch_candles_angel_one().")


def fetch_candles_zerodha_kite(instrument_token: int) -> pd.DataFrame:
    """Placeholder for Zerodha Kite Connect 5-minute candle fetcher."""
    raise NotImplementedError("Wire Zerodha Kite credentials to enable fetch_candles_zerodha_kite().")


def get_market_candles(item: dict[str, str]) -> pd.DataFrame:
    if DATA_PROVIDER == "upstox" or (DATA_PROVIDER == "auto" and os.getenv("UPSTOX_ACCESS_TOKEN", "").strip()):
        try:
            return fetch_candles_upstox(item["upstox_key"])
        except Exception as exc:
            log.warning("Upstox fetch failed for %s (%s); falling back to Yahoo Finance.", item["name"], exc)
    elif DATA_PROVIDER == "angel_one":
        return fetch_candles_angel_one(item["name"])
    elif DATA_PROVIDER == "zerodha":
        return fetch_candles_zerodha_kite(0)
    return fetch_candles_yfinance(item["yf_symbol"])


def compute_technical_snapshot(df: pd.DataFrame) -> dict[str, Any]:
    if len(df) < 30:
        raise ValueError("Need at least 30 candles to compute reliable indicators.")

    data = df.copy()
    data["ema9"] = data["close"].ewm(span=9, adjust=False).mean()
    data["ema21"] = data["close"].ewm(span=21, adjust=False).mean()

    tp = (data["high"] + data["low"] + data["close"]) / 3.0
    vol = data["volume"].replace(0, np.nan)
    trade_date = data.index.date
    data["vwap"] = ((tp * vol).groupby(trade_date).cumsum() / vol.groupby(trade_date).cumsum()).fillna(tp)

    delta = data["close"].diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    data["rsi14"] = rsi.where(loss != 0, np.where(gain > 0, 100.0, 50.0)).fillna(50.0)

    prev_close = data["close"].shift(1)
    tr = pd.concat(
        [data["high"] - data["low"], (data["high"] - prev_close).abs(), (data["low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    data["atr14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    data["vol_sma20"] = data["volume"].rolling(20).mean()

    bar = data.iloc[-2]  # Confirmed closed candle only
    prev_bar = data.iloc[-3]
    vol_avg = float(bar["vol_sma20"]) if pd.notna(bar["vol_sma20"]) else 0.0
    recent_20 = data.iloc[-22:-2]

    return {
        "candle_time_ist": data.index[-2].strftime("%Y-%m-%d %H:%M IST"),
        "open": round(float(bar["open"]), 2),
        "high": round(float(bar["high"]), 2),
        "low": round(float(bar["low"]), 2),
        "close": round(float(bar["close"]), 2),
        "prev_close": round(float(prev_bar["close"]), 2),
        "volume": int(bar["volume"]),
        "volume_20_avg": round(vol_avg, 1),
        "volume_ratio_vs_20avg": round(float(bar["volume"]) / vol_avg, 2) if vol_avg > 0 else None,
        "ema_9": round(float(bar["ema9"]), 2),
        "ema_21": round(float(bar["ema21"]), 2),
        "vwap": round(float(bar["vwap"]), 2),
        "rsi_14": round(float(bar["rsi14"]), 2),
        "atr_14": round(float(bar["atr14"]), 2),
        "prior_20bar_high": round(float(recent_20["high"].max()), 2),
        "prior_20bar_low": round(float(recent_20["low"].min()), 2),
    }


def fetch_recent_news(query_name: str, limit: int = 3) -> list[str]:
    try:
        q = urllib.parse.quote(f"{query_name} NSE India stock market")
        url = f"https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en"
        resp = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
        return [(item.findtext("title") or "").strip() for item in root.findall(".//item")[:limit] if item.findtext("title")]
    except Exception:
        return []


# ---------------------------------------------------------------------------
# 3. AI Research Engine (Local Ollama / Gemini / OpenAI / Zero-Key Rules)
# ---------------------------------------------------------------------------
def resolve_ollama_base_url(raw_url: str) -> str:
    url = (raw_url or "http://localhost:11434").strip().rstrip("/")
    in_docker = os.getenv("IN_DOCKER", "").strip().lower() in ("1", "true", "yes")
    if in_docker:
        return url.replace("127.0.0.1", "host.docker.internal").replace("localhost", "host.docker.internal")
    return url.replace("host.docker.internal", "localhost")


def deterministic_rules_analyst(payload: dict[str, Any]) -> str:
    """Zero-API-key institutional rule engine used when no cloud LLM key is configured on GitHub Actions."""
    md = payload["market_data"]
    close, ema9, ema21, vwap = float(md["close"]), float(md["ema_9"]), float(md["ema_21"]), float(md["vwap"])
    rsi, atr = float(md["rsi_14"]), float(md["atr_14"])
    vol_ratio = md.get("volume_ratio_vs_20avg")
    if atr <= 0 or close <= 0:
        return "NO_TRADE"
    if vol_ratio is not None and float(vol_ratio) < 1.0:
        return "NO_TRADE"

    bull_factors = sum([close > vwap, ema9 > ema21 and close > ema9, 55.0 <= rsi <= 70.0, close > float(md["prior_20bar_high"])])
    bear_factors = sum([close < vwap, ema9 < ema21 and close < ema9, 30.0 <= rsi <= 45.0, close < float(md["prior_20bar_low"])])
    if bull_factors >= 3:
        action, d = "BUY", 1
    elif bear_factors >= 3:
        action, d = "SELL", -1
    else:
        return "NO_TRADE"

    risk = 1.5 * atr
    sl = close - d * risk
    tp1, tp2 = close + d * risk * 1.2, close + d * risk * 2.0
    risk_pct = abs(close - sl) / close * 100.0
    ez_lo, ez_hi = close - 0.15 * atr, close + 0.15 * atr
    vol_txt = f"{vol_ratio:.2f}x 20-bar avg" if vol_ratio is not None else "index spot (no cash volume)"
    headline = (payload.get("recent_news_headlines") or ["No major headline catalyst reported"])[0]
    return (
        f"🚨 *MARKET ALERT: {payload['instrument']}* 🚨\n"
        f"*Action:* {action} | *Segment:* {payload['segment']}\n"
        f"*Timeframe:* {payload['timeframe']} ({md['candle_time_ist']})\n\n"
        f"🎯 *Trade Levels:*\n"
        f"• *Entry Zone:* ₹{ez_lo:.2f} - ₹{ez_hi:.2f}\n"
        f"• *Stop-Loss:* ₹{sl:.2f} (Risk: {risk_pct:.2f}%)\n"
        f"• *Target 1:* ₹{tp1:.2f}\n"
        f"• *Target 2:* ₹{tp2:.2f}\n\n"
        f"📊 *Technical & Research Rationale:*\n"
        f"• *Trend & Structure:* Close ₹{close:.2f} aligned with VWAP ₹{vwap:.2f} and 9/21 EMA ({ema9:.2f}/{ema21:.2f}).\n"
        f"• *Momentum & Volume:* RSI(14) at {rsi:.1f} with {vol_txt} and ATR(14) {atr:.2f}.\n"
        f"• *Catalyst/Sentiment:* {headline}.\n\n"
        f"⚠️ _Disclaimer: For educational and research purposes only. Consult a SEBI-registered advisor before trading._"
    )


def query_llm_analyst(payload: dict[str, Any]) -> str:
    provider = os.getenv("LLM_PROVIDER", LLM_PROVIDER).strip().lower()
    if provider == "rules" or (os.getenv("GITHUB_ACTIONS") == "true" and provider == "ollama"):
        if os.getenv("GEMINI_API_KEY", "").strip():
            provider = "gemini"
        elif os.getenv("OPENAI_API_KEY", "").strip():
            provider = "openai"
        else:
            return deterministic_rules_analyst(payload)
    elif provider == "gemini" and not os.getenv("GEMINI_API_KEY", "").strip():
        return deterministic_rules_analyst(payload)
    elif provider == "openai" and not os.getenv("OPENAI_API_KEY", "").strip():
        return deterministic_rules_analyst(payload)

    user_prompt = (
        "Analyze the following live NSE 5-minute market snapshot and recent headlines. "
        "Follow every strict rule. Reply ONLY with NO_TRADE or the exact Telegram alert format:\n\n"
        f"{json.dumps(payload, indent=2)}"
    )

    if provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        body = {
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": 600},
        }
        resp = requests.post(url, json=body, timeout=30)
        resp.raise_for_status()
        return resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()

    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
        resp = requests.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "temperature": 0.1,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()

    ollama_url = resolve_ollama_base_url(os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    model = os.getenv("OLLAMA_MODEL", "llama3.1").strip()
    resp = requests.post(
        f"{ollama_url}/api/chat",
        json={
            "model": model,
            "stream": False,
            "options": {"temperature": 0.1},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        },
        timeout=90,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"].strip()


# ---------------------------------------------------------------------------
# 4. Smart Filtering & Telegram Broadcasting
# ---------------------------------------------------------------------------
def extract_action(alert_text: str) -> str:
    m = re.search(r"Action:\*?\s*(BUY|SELL)", alert_text, re.IGNORECASE)
    return m.group(1).upper() if m else "SIGNAL"


async def broadcast_telegram(bot: Bot, chat_id: str, text: str) -> None:
    try:
        await bot.send_message(chat_id=chat_id, text=text, parse_mode=ParseMode.MARKDOWN, disable_web_page_preview=True)
    except TelegramError as exc:
        log.warning("Markdown send failed (%s); retrying as plain text.", exc)
        await bot.send_message(chat_id=chat_id, text=text, disable_web_page_preview=True)


async def run_scan_cycle(bot: Bot, chat_id: str, dedup: AlertDeduplicator) -> None:
    for item in WATCHLIST:
        name = item["name"]
        try:
            df = get_market_candles(item)
            snapshot = compute_technical_snapshot(df)
            headlines = fetch_recent_news(name, limit=3)

            payload = {
                "instrument": name,
                "segment": item["segment"],
                "timeframe": "5m Intraday",
                "current_time_ist": datetime.now(IST).strftime("%Y-%m-%d %H:%M IST"),
                "market_data": snapshot,
                "recent_news_headlines": headlines,
            }

            ai_reply = query_llm_analyst(payload)
            if not ai_reply or "NO_TRADE" in ai_reply.upper():
                log.info("%s -> NO_TRADE (staying silent)", name)
                continue

            action = extract_action(ai_reply)
            if dedup.is_duplicate(name, action):
                log.info("%s (%s) suppressed: duplicate within %d min.", name, action, DEDUP_COOLDOWN_MINUTES)
                continue

            tagged_reply = ai_reply if "[Signal 2" in ai_reply else f"*[Signal 2 · AI Quant Analyst]*\n{ai_reply}"
            await broadcast_telegram(bot, chat_id, tagged_reply)
            dedup.record(name, action)
            log.info("Broadcasted %s %s alert to Telegram chat %s.", name, action, chat_id)
        except Exception as exc:
            log.error("Error processing %s: %s", name, exc)


async def scheduler_loop(run_once: bool = False, ignore_hours: bool = False) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHANNEL_ID", "").strip() or os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        raise RuntimeError("Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHANNEL_ID (or TELEGRAM_CHAT_ID) in .env")

    bot = Bot(token=token)
    state_file = os.getenv("AI_BOT_STATE_FILE", str(APP_ROOT / "state" / "ai_bot_dedup_state.json"))
    dedup = AlertDeduplicator(cooldown_minutes=DEDUP_COOLDOWN_MINUTES, state_file=state_file)
    log.info("AI Market Alert Bot started | data=%s | llm=%s | chat=%s", DATA_PROVIDER, LLM_PROVIDER, chat_id)

    if run_once:
        if ignore_hours or is_indian_market_hours():
            await run_scan_cycle(bot, chat_id, dedup)
        else:
            log.info("Outside NSE market hours (Mon-Fri 09:15-15:15 IST). Exiting quietly.")
        return

    while True:
        try:
            if ignore_hours or is_indian_market_hours():
                await run_scan_cycle(bot, chat_id, dedup)
            else:
                log.info("Outside NSE market hours (Mon-Fri 09:15-15:15 IST). Sleeping...")
        except Exception as exc:
            log.error("Scan cycle error: %s", exc)
        await asyncio.sleep(SCAN_INTERVAL_SECONDS)


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone AI Research & Telegram Market Alert Bot for NSE.")
    parser.add_argument("--run-once", action="store_true", help="Run a single scan immediately and exit.")
    parser.add_argument("--ignore-hours", action="store_true", help="Run even outside NSE market hours.")
    args = parser.parse_args()
    try:
        asyncio.run(scheduler_loop(run_once=args.run_once, ignore_hours=args.ignore_hours))
    except KeyboardInterrupt:
        log.info("Shutting down AI Market Alert Bot.")


if __name__ == "__main__":
    main()
