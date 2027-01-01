"""Standalone Upstox Breakout Telegram Signal Bot (Python 3.10+, standard library only).

Zero dependency on indicator_lab. Supports NSE/BSE equities, indices (NSE_INDEX|Nifty 50),
and F&O contracts via Upstox API v3 with interactive Telegram commands (/analyze, /watch,
/unwatch, /watches) and cron/GitHub Actions mode (--check-once).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")
BASE = "https://api.upstox.com"
INTERVALS = {
    "1m": ("minutes", 1, 60),
    "3m": ("minutes", 3, 180),
    "5m": ("minutes", 5, 300),
    "15m": ("minutes", 15, 900),
    "30m": ("minutes", 30, 1800),
    "1h": ("hours", 1, 3600),
    "1d": ("days", 1, 86400),
}

APP_ROOT = Path(__file__).resolve().parent
DB = APP_ROOT / "state" / "signal_bot_state.sqlite3"
_INSTRUMENT_KEY_RE = re.compile(r"^(NSE_EQ|BSE_EQ|NSE_INDEX|BSE_INDEX|NSE_FO|BSE_FO)\|[A-Za-z0-9 ._-]+$")


def get_json(url: str, headers: dict[str, str]) -> dict:
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=40) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"API returned HTTP {exc.code}") from None
    except (urllib.error.URLError, TimeoutError, ValueError):
        raise RuntimeError("Network or response error") from None


@dataclass(frozen=True)
class Candle:
    open_time: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    close_time: int


def parse_candles(raw: list, interval: str, now: datetime | None = None) -> list[Candle]:
    seconds = INTERVALS[interval][2]
    now = now or datetime.now(IST)
    result: dict[int, Candle] = {}
    for row in raw:
        start = datetime.fromisoformat(row[0]).astimezone(IST)
        end = start + timedelta(seconds=seconds)
        if interval == "1d":
            end = start.replace(hour=15, minute=30, second=0, microsecond=0)
            if end + timedelta(minutes=5) > now:
                continue
        elif end + timedelta(seconds=5) > now:
            continue
        values = list(map(float, row[1:6]))
        if len(values) != 5 or min(values[:4]) <= 0 or values[4] < 0:
            continue
        op, hi, lo, close, vol = values
        if hi < max(op, close, lo) or lo > min(op, close):
            continue
        ms = int(start.timestamp() * 1000)
        result[ms] = Candle(ms, op, hi, lo, close, vol, int(end.timestamp() * 1000))
    return [result[k] for k in sorted(result)][-250:]


class Upstox:
    def __init__(self, token: str, key: str) -> None:
        if not token or not key:
            raise ValueError("Set UPSTOX_ACCESS_TOKEN and UPSTOX_INSTRUMENT_KEY.")
        if not _INSTRUMENT_KEY_RE.fullmatch(key):
            raise ValueError(
                "Use a valid Upstox instrument key such as NSE_INDEX|Nifty 50, "
                "NSE_EQ|INE848E01016, or NSE_FO|<contract_key>."
            )
        self.key = key
        self.headers = {"Authorization": "Bearer " + token, "Accept": "application/json"}
        self.cache: dict[tuple[str, object], list] = {}

    def fetch(self, path: str) -> dict:
        data = get_json(BASE + path, self.headers)
        if data.get("status") != "success":
            raise RuntimeError("Upstox request failed")
        return data["data"]

    def candles(self, interval: str) -> list[Candle]:
        if interval not in INTERVALS:
            raise ValueError(f"Supported intervals: {', '.join(INTERVALS)}.")
        unit, n, _ = INTERVALS[interval]
        key = urllib.parse.quote(self.key, safe="")
        today = datetime.now(IST).date()
        cache_key = (interval, today)
        if cache_key not in self.cache:
            days = 365 if interval == "1d" else 80 if interval in ("30m", "1h") else 25
            start = today - timedelta(days=days)
            end = today - timedelta(days=1)
            path = f"/v3/historical-candle/{key}/{unit}/{n}/{end}/{start}"
            history = self.fetch(path).get("candles", [])
            self.cache = {k: v for k, v in self.cache.items() if k[1] == today}
            self.cache[cache_key] = history
        raw = list(self.cache[cache_key])
        raw += self.fetch(f"/v3/historical-candle/intraday/{key}/{unit}/{n}").get("candles", [])
        return parse_candles(raw, interval)

    def ltp(self) -> float:
        query = urllib.parse.urlencode({"instrument_key": self.key})
        data = self.fetch("/v3/market-quote/ltp?" + query)
        for quote in data.values():
            if quote.get("instrument_token") == self.key:
                return float(quote["last_price"])
        raise RuntimeError("No quote returned for instrument")


def ema(values: list[float], period: int) -> list[float]:
    result = [values[0]]
    alpha = 2 / (period + 1)
    for value in values[1:]:
        result.append(alpha * value + (1 - alpha) * result[-1])
    return result


def wilder(values: list[float], period: int) -> list[float | None]:
    result: list[float | None] = [None] * len(values)
    if len(values) < period:
        return result
    result[period - 1] = sum(values[:period]) / period
    for i in range(period, len(values)):
        prev = result[i - 1]
        assert prev is not None
        result[i] = (prev * (period - 1) + values[i]) / period
    return result


def indicators(rows: list[Candle]):
    closes = [r.close for r in rows]
    fast, slow = ema(closes, 20), ema(closes, 50)
    changes = [b - a for a, b in zip(closes, closes[1:])]
    gains = wilder([max(x, 0.0) for x in changes], 14)
    losses = wilder([max(-x, 0.0) for x in changes], 14)
    rsi = [None] + [
        None
        if g is None or l is None
        else (50.0 if g == l == 0 else 100.0 if l == 0 else 100.0 - 100.0 / (1.0 + g / l))
        for g, l in zip(gains, losses)
    ]
    tr = [
        max(r.high - r.low, abs(r.high - rows[i - 1].close), abs(r.low - rows[i - 1].close))
        for i, r in enumerate(rows)
        if i > 0
    ]
    atr = [None] + wilder(tr, 14)
    return fast, slow, rsi, atr


def evaluate(rows: list[Candle], index: int | None = None, series=None):
    i = len(rows) - 1 if index is None else index
    if i < 100:
        raise ValueError("At least 101 closed candles are required")
    fast, slow, rsi, atr = series or indicators(rows)
    bar = rows[i]
    prior = rows[i - 20 : i]
    resistance = max(r.high for r in prior)
    average_volume = sum(r.volume for r in prior) / 20
    has_volume = average_volume > 0
    ratio = bar.volume / average_volume if has_volume else 0.0

    checks: dict[str, bool] = {
        "EMA20 > EMA50 and close > EMA20": fast[i] > slow[i] and bar.close > fast[i],
        "Close above prior 20-candle high": bar.close > resistance,
        "RSI between 50 and 75": (rsi[i] is not None) and (50 < rsi[i] < 75),
    }
    if has_volume:
        checks["Volume at least 1.2x prior average"] = ratio >= 1.2
    else:
        checks["Volume filter N/A (index spot)"] = True

    volatility = atr[i] or 0.0
    signal = None
    if all(checks.values()) and volatility > 0:
        entry = bar.close
        stop = min(min(r.low for r in rows[i - 10 : i + 1]), entry - 1.5 * volatility)
        if stop > 0 and entry > stop:
            signal = (entry, stop, entry + 2 * (entry - stop))
    return checks, signal, (fast[i], slow[i], rsi[i] or 50.0, volatility, ratio)


def backtest(rows: list[Candle], horizon: int = 20, cost_bps: float = 5, slippage_bps: float = 5) -> dict:
    """Single-position, next-open simulation. Indicators at i use only data through i."""
    if len(rows) < 102 + horizon:
        raise ValueError("Not enough closed candles for backtesting.")
    series = indicators(rows)
    trades: list[float] = []
    i = 100
    while i + horizon < len(rows):
        _, signal, _ = evaluate(rows, i, series)
        if not signal:
            i += 1
            continue
        _, stop, target = signal
        fill = rows[i + 1].open * (1 + slippage_bps / 10000)
        if not stop < fill < target:
            i += 1
            continue
        exit_index = i + horizon
        exit_price = rows[exit_index].close
        for j in range(i + 1, i + horizon + 1):
            bar = rows[j]
            if bar.open <= stop:
                exit_index, exit_price = j, bar.open
                break
            if bar.low <= stop:
                exit_index, exit_price = j, stop
                break
            if bar.high >= target:
                exit_index, exit_price = j, target
                break
        exit_fill = exit_price * (1 - slippage_bps / 10000)
        fees = (fill + exit_fill) * cost_bps / 10000
        net_r = (exit_fill - fill - fees) / (fill - stop)
        trades.append(net_r)
        i = exit_index + 1
    wins = sum(r > 0 for r in trades)
    return {
        "closed_candles": len(rows),
        "trades": len(trades),
        "net_wins": wins,
        "win_rate_pct": round(100 * wins / len(trades), 2) if trades else None,
        "mean_net_R": round(sum(trades) / len(trades), 3) if trades else None,
        "cost_bps_per_side": cost_bps,
        "slippage_bps_per_side": slippage_bps,
        "max_holding_candles": horizon,
    }


def price(x: float) -> str:
    return f"{x:.2f}"


def report(market: Upstox, interval: str, rows: list[Candle]) -> str:
    checks, signal, (fast, slow, rsi, atr, ratio) = evaluate(rows)
    stamp = datetime.fromtimestamp(rows[-1].open_time / 1000, IST).strftime("%Y-%m-%d %H:%M IST")
    vol_txt = f"{ratio:.2f}x prior 20-bar avg" if ratio > 0 else "N/A (index spot)"
    age = time.time() - rows[-1].close_time / 1000
    stale = age > max(600, INTERVALS[interval][2] * 2)
    try:
        ltp_txt = f"Latest Upstox quote ₹{price(market.ltp())}"
    except RuntimeError:
        ltp_txt = "Latest quote unavailable (closed-candle reference used)"

    if stale:
        signal = None

    if signal:
        entry, stop, target2 = signal
        risk_pts = entry - stop
        target1 = entry + risk_pts
        risk_pct = (risk_pts / entry * 100.0) if entry > 0 else 0.0
        ez_band = 0.15 * atr if atr > 0 else 0.15 * risk_pts
        ez_lo, ez_hi = entry - ez_band, entry + ez_band
        display_name = "NIFTY 50" if market.key == "NSE_INDEX|Nifty 50" else market.key
        segment = (
            "Index / Derivatives"
            if market.key.startswith(("NSE_INDEX|", "BSE_INDEX|"))
            else "Futures / Options"
            if market.key.startswith(("NSE_FO|", "BSE_FO|"))
            else "Cash Equity"
        )
        tf_label = "Daily Swing" if interval == "1d" else f"{interval} Intraday"
        return "\n".join(
            [
                f"🚨 MARKET ALERT: {display_name} 🚨",
                "Source: Signal 1 · Upstox Breakout",
                f"Action: BUY | Segment: {segment}",
                f"Timeframe: {tf_label} ({stamp})",
                "",
                "🎯 Trade Levels:",
                f"• Entry Zone: ₹{price(ez_lo)} - ₹{price(ez_hi)}",
                f"• Stop-Loss: ₹{price(stop)} (Risk: {risk_pct:.2f}%)",
                f"• Target 1: ₹{price(target1)} (1R)",
                f"• Target 2: ₹{price(target2)} (2R)",
                "",
                "📊 Technical & Research Rationale:",
                f"• Trend & Structure: Close ₹{price(entry)} broke above prior 20-bar high with EMA20 ({price(fast)}) > EMA50 ({price(slow)}).",
                f"• Momentum & Volume: RSI(14) at {rsi:.1f}, ATR(14) at {price(atr)}, volume {vol_txt}.",
                f"• Catalyst/Sentiment: {ltp_txt}; Upstox v3 live closed-candle verification.",
                "",
                "⚠️ Disclaimer: For educational and research purposes only. Consult a SEBI-registered advisor before trading.",
            ]
        )

    lines = [
        "NO_TRADE",
        f"[Signal 1 · Upstox Breakout] {market.key} · {interval} · {stamp}",
        f"Close ₹{price(rows[-1].close)} | EMA20 {price(fast)} | EMA50 {price(slow)} | RSI {rsi:.1f} | ATR {price(atr)}",
        ltp_txt,
    ]
    if stale:
        lines.append("Last candle is stale — staying silent on automated watches.")
    lines += ["Conditions:"] + [f"{'PASS' if ok else 'FAIL'} · {name}" for name, ok in checks.items()]
    lines.append("⚠️ Disclaimer: For educational and research purposes only. Consult a SEBI-registered advisor before trading.")
    return "\n".join(lines)


class Bot:
    def __init__(self, token: str, market: Upstox, db: str | Path) -> None:
        self.root = f"https://api.telegram.org/bot{token}/"
        self.market = market
        db_path = Path(db)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(db_path)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS watches "
            "(chat INTEGER, instrument TEXT, interval TEXT, last INTEGER, PRIMARY KEY(chat,instrument,interval))"
        )
        self.db.commit()

    def api(self, method: str, payload: dict):
        data = json.dumps(payload).encode()
        req = urllib.request.Request(self.root + method, data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=45) as response:
                result = json.load(response)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"Telegram HTTP {exc.code}") from None
        except (urllib.error.URLError, TimeoutError, ValueError):
            raise RuntimeError("Telegram connection error") from None
        if not result.get("ok"):
            raise RuntimeError("Telegram request failed")
        return result["result"]

    def send(self, chat: int, message: str) -> None:
        self.api("sendMessage", {"chat_id": chat, "text": message})

    def _allowed_chats(self) -> set[str]:
        raw = os.getenv("TELEGRAM_ALLOWED_CHAT_IDS", "").strip() or os.getenv("TELEGRAM_CHAT_ID", "").strip()
        return {x.strip() for x in raw.split(",") if x.strip()}

    def seed_default_watches(self, chat_id: str | int | None = None, intervals_csv: str | None = None) -> list[str]:
        raw_cid = str(chat_id if chat_id is not None else os.getenv("TELEGRAM_CHAT_ID", "")).strip()
        if not raw_cid:
            return []
        try:
            cid = int(raw_cid)
        except ValueError:
            return []
        existing = self.db.execute(
            "SELECT COUNT(*) FROM watches WHERE chat=? AND instrument=?", (cid, self.market.key)
        ).fetchone()[0]
        if existing > 0:
            return []
        raw_ivs = intervals_csv if intervals_csv is not None else os.getenv("SIGNAL_BOT_AUTO_WATCH_INTERVALS", "5m")
        seeded: list[str] = []
        for iv in [x.strip() for x in str(raw_ivs).split(",") if x.strip()]:
            if iv in INTERVALS:
                self.db.execute("INSERT OR IGNORE INTO watches VALUES (?,?,?,?)", (cid, self.market.key, iv, 0))
                seeded.append(iv)
        if seeded:
            self.db.commit()
        return seeded

    def handle(self, message: dict) -> None:
        chat = message["chat"]
        if chat["type"] != "private":
            return
        cid = chat["id"]
        allowed = self._allowed_chats()
        if allowed and str(cid) not in allowed:
            return
        parts = message.get("text", "").split()
        if not parts:
            return
        command = parts[0].split("@")[0].lower()
        if command in ("/start", "/help"):
            self.send(
                cid,
                f"Instrument {self.market.key}\n"
                "/analyze 5m — current breakout analysis\n"
                "/watch 5m — alert on new closed-candle setups\n"
                "/unwatch 5m — remove alert\n"
                "/watches — list active alerts\n"
                f"Intervals: {', '.join(INTERVALS)}\n"
                "Long breakout setups only. No orders are placed.",
            )
        elif command == "/watches":
            items = self.db.execute(
                "SELECT interval FROM watches WHERE chat=? AND instrument=?", (cid, self.market.key)
            ).fetchall()
            self.send(cid, ", ".join(x[0] for x in items) or "No active watches.")
        elif command in ("/analyze", "/watch", "/unwatch"):
            if len(parts) != 2 or parts[1] not in INTERVALS:
                self.send(cid, f"Usage: {command} 5m. Intervals: {', '.join(INTERVALS)}")
                return
            interval = parts[1]
            try:
                if command == "/unwatch":
                    self.db.execute(
                        "DELETE FROM watches WHERE chat=? AND instrument=? AND interval=?",
                        (cid, self.market.key, interval),
                    )
                    self.db.commit()
                    self.send(cid, "Watch removed.")
                    return
                rows = self.market.candles(interval)
                evaluate(rows)
                if command == "/analyze":
                    self.send(cid, report(self.market, interval, rows))
                else:
                    self.db.execute(
                        "INSERT OR REPLACE INTO watches VALUES (?,?,?,?)",
                        (cid, self.market.key, interval, rows[-1].open_time),
                    )
                    self.db.commit()
                    self.send(cid, f"Watching {self.market.key} {interval} on closed candles.")
            except (ValueError, RuntimeError) as exc:
                self.send(cid, f"Unable to complete request: {exc}")

    def check_watches(self) -> None:
        intervals = self.db.execute(
            "SELECT DISTINCT interval FROM watches WHERE instrument=?", (self.market.key,)
        ).fetchall()
        for (interval,) in intervals:
            try:
                rows = self.market.candles(interval)
                if not rows:
                    continue
                age = time.time() - rows[-1].close_time / 1000
                if age > max(600, INTERVALS[interval][2] * 2):
                    continue
                stamp = rows[-1].open_time
                watchers = self.db.execute(
                    "SELECT chat FROM watches WHERE instrument=? AND interval=? AND last<?",
                    (self.market.key, interval, stamp),
                ).fetchall()
                if not watchers:
                    continue
                _, signal, _ = evaluate(rows)
                message = report(self.market, interval, rows) if signal else None
                for (cid,) in watchers:
                    if message:
                        self.send(cid, message)
                    self.db.execute(
                        "UPDATE watches SET last=? WHERE chat=? AND instrument=? AND interval=?",
                        (stamp, cid, self.market.key, interval),
                    )
                    self.db.commit()
            except (ValueError, RuntimeError):
                print(f"Watch check failed for {interval}; will retry.", flush=True)

    def run(self) -> None:
        offset = 0
        next_check = 0.0
        seeded = self.seed_default_watches()
        if seeded:
            print(f"Auto-watching {self.market.key} on {', '.join(seeded)} for default chat.", flush=True)
        print(f"Upstox breakout bot running for {self.market.key}. Press Ctrl+C to stop.", flush=True)
        while True:
            try:
                if time.monotonic() >= next_check:
                    self.check_watches()
                    next_check = time.monotonic() + 30
                updates = self.api(
                    "getUpdates", {"offset": offset, "timeout": 10, "allowed_updates": ["message"]}
                )
                for update in updates:
                    if "message" in update:
                        self.handle(update["message"])
                    offset = update["update_id"] + 1
            except RuntimeError:
                print("Connection or Telegram error; retrying.", flush=True)
                time.sleep(5)


def load_local_settings() -> None:
    """Load telegram_signal_bot/.env (completely independent of indicator_lab)."""
    for path in (APP_ROOT / ".env", APP_ROOT.parent / ".env"):
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            if value:
                os.environ.setdefault(key.strip(), value)


def main() -> None:
    load_local_settings()
    parser = argparse.ArgumentParser(description="Standalone Upstox Breakout Telegram Signal Bot.")
    parser.add_argument("--analyze", metavar="INTERVAL")
    parser.add_argument("--backtest", metavar="INTERVAL")
    parser.add_argument("--check-once", action="store_true", help="Run one closed-candle check pass and exit (cron mode).")
    parser.add_argument("--instrument", metavar="KEY", help="Override UPSTOX_INSTRUMENT_KEY.")
    args = parser.parse_args()
    if args.analyze and args.backtest:
        parser.error("Choose either --analyze or --backtest.")
    try:
        instrument_key = (args.instrument or os.getenv("UPSTOX_INSTRUMENT_KEY", "NSE_INDEX|Nifty 50")).strip()
        market = Upstox(os.getenv("UPSTOX_ACCESS_TOKEN", "").strip(), instrument_key)
        if args.backtest:
            if args.backtest not in INTERVALS:
                raise ValueError(f"Unsupported interval. Choose from: {', '.join(INTERVALS)}")
            print(json.dumps(backtest(market.candles(args.backtest)), indent=2))
            return
        if args.analyze:
            if args.analyze not in INTERVALS:
                raise ValueError(f"Unsupported interval. Choose from: {', '.join(INTERVALS)}")
            print(report(market, args.analyze, market.candles(args.analyze)))
            return
        token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        if not token:
            raise ValueError("Set TELEGRAM_BOT_TOKEN before starting the bot.")
        db_path = os.getenv("SIGNAL_BOT_DB_PATH") or os.getenv("BOT_DB_PATH") or str(DB)
        bot = Bot(token, market, db_path)
        if args.check_once:
            bot.seed_default_watches()
            bot.check_watches()
            return
        bot.run()
    except (ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from None
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
