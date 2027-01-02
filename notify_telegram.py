"""15-minute Multi-Timeframe Index Trading Telegram Notifier for Stock Agent.

Automatically scans configured indices across multiple timeframes and strategies
(default: scalp on 5m, quant on 15m, swing on 1h and 1d) using the 5-pillar
IndexQuantAgent (Upstox v2 live candles & option chain when UPSTOX_ACCESS_TOKEN
is set, otherwise Yahoo Finance). Enforces NSE hours in IST, deduplicates alerts
per (index, timeframe, strategy) with strategy-aware cooldowns, and sends crisp
HTML trade alerts to Telegram.
"""

from __future__ import annotations

import argparse
from datetime import datetime, time as dt_time, timedelta, timezone
import html
import json
import os
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
import httpx

from agent.analyzer import IndexQuantAgent
from agent.market_data import (
    MarketBundle,
    fetch_live_market_data,
    generate_demo_bundle,
)
from agent.models import DerivativesData, TradeReport
from agent.upstox_client import UpstoxClient, resolve_upstox_instrument_key

IST = timezone(timedelta(hours=5, minutes=30), name="IST")
NSE_OPEN = dt_time(9, 15)
NSE_CLOSE = dt_time(15, 30)
DEFAULT_INDICES = ["NIFTY50", "BANKNIFTY", "FINNIFTY", "SENSEX"]
DEFAULT_PROFILES = "scalp:5m,quant:15m,swing:1h,swing:1d"
DEFAULT_STATE_PATH = Path("state/telegram_notifier_state.json")
CONFIDENCE_RANK = {"Low": 1, "Medium": 2, "High": 3}
VALID_STRATEGIES = {"quant", "scalp", "swing"}
VALID_TIMEFRAMES = {"1m", "3m", "5m", "15m", "1h", "1d"}
TELEGRAM_MAX_LEN = 4096

DEFAULT_STRATEGY_COOLDOWN_MINUTES: dict[tuple[str, str], int] = {
    ("scalp", "1m"): 15,
    ("scalp", "3m"): 20,
    ("scalp", "5m"): 30,
    ("quant", "5m"): 30,
    ("quant", "15m"): 45,
    ("swing", "1h"): 120,
    ("swing", "1d"): 240,
}


def is_nse_market_open(now_ist: Optional[datetime] = None) -> bool:
    """Return True during NSE regular trading hours (Mon-Fri, 09:15-15:30 IST)."""
    dt = now_ist.astimezone(IST) if now_ist else datetime.now(IST)
    if dt.weekday() >= 5:
        return False
    current_time = dt.time()
    return NSE_OPEN <= current_time <= NSE_CLOSE


def load_state(state_path: Path) -> dict[str, Any]:
    """Load persisted alert deduplication state, returning an empty dict if missing/corrupt."""
    if not state_path.exists():
        return {"alerts": {}}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("alerts"), dict):
            return data
    except (OSError, json.JSONDecodeError):
        pass
    return {"alerts": {}}


def save_state(state_path: Path, state: dict[str, Any]) -> None:
    """Persist deduplication state atomically."""
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = state_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
    tmp_path.replace(state_path)


def make_alert_key(index_key: str, timeframe: str, strategy: str) -> str:
    return f"{index_key.upper()}|{timeframe.lower()}|{strategy.lower()}"


def parse_profiles(raw: str) -> list[tuple[str, str]]:
    """Parse 'scalp:5m,quant:15m,swing:1h,swing:1d' into deduplicated (strategy, timeframe) tuples."""
    profiles: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for part in raw.split(","):
        token = part.strip().lower()
        if not token:
            continue
        if ":" not in token:
            raise ValueError(f"Invalid profile '{part}': expected 'strategy:timeframe' (e.g. scalp:5m).")
        strategy, timeframe = [item.strip() for item in token.split(":", 1)]
        if strategy not in VALID_STRATEGIES:
            raise ValueError(f"Unsupported strategy '{strategy}'. Valid: {sorted(VALID_STRATEGIES)}")
        if timeframe not in VALID_TIMEFRAMES:
            raise ValueError(f"Unsupported timeframe '{timeframe}'. Valid: {sorted(VALID_TIMEFRAMES)}")
        pair = (strategy, timeframe)
        if pair not in seen:
            seen.add(pair)
            profiles.append(pair)
    if not profiles:
        return parse_profiles(DEFAULT_PROFILES)
    return profiles


def resolve_cooldown_minutes(
    strategy: str,
    timeframe: str,
    override_minutes: Optional[int] = None,
) -> int:
    """Return explicit cooldown override if provided, else smart default by strategy/timeframe."""
    if override_minutes is not None and override_minutes >= 0:
        return override_minutes
    return DEFAULT_STRATEGY_COOLDOWN_MINUTES.get((strategy.lower(), timeframe.lower()), 45)


def should_send_report(
    report: TradeReport,
    index_key: str,
    timeframe: str,
    strategy: str,
    state: dict[str, Any],
    *,
    now_utc: Optional[datetime] = None,
    cooldown_minutes: int = 45,
    min_confidence: str = "Medium",
    send_wait: bool = False,
) -> tuple[bool, str]:
    """Decide whether a TradeReport should trigger a Telegram notification."""
    if report.signal == "NO TRADE - WAIT" and not send_wait:
        return False, "signal is NO TRADE - WAIT"

    if report.signal in ("BUY", "SELL"):
        if CONFIDENCE_RANK.get(report.confidence, 0) < CONFIDENCE_RANK.get(min_confidence, 2):
            return False, f"confidence {report.confidence} below minimum {min_confidence}"

    now = now_utc or datetime.now(timezone.utc)
    key = make_alert_key(index_key, timeframe, strategy)
    prev = state.get("alerts", {}).get(key)
    if not prev:
        return True, "first alert for key"

    prev_signal = prev.get("signal")
    if prev_signal != report.signal:
        return True, f"signal changed ({prev_signal} -> {report.signal})"

    prev_sent_raw = prev.get("sent_at")
    if prev_sent_raw:
        try:
            prev_sent = datetime.fromisoformat(prev_sent_raw)
            if prev_sent.tzinfo is None:
                prev_sent = prev_sent.replace(tzinfo=timezone.utc)
            elapsed_mins = (now - prev_sent).total_seconds() / 60.0
            if elapsed_mins < cooldown_minutes:
                remaining = max(1, int(round(cooldown_minutes - elapsed_mins)))
                return False, f"cooldown active ({remaining}m left for {report.signal})"
        except ValueError:
            return True, "previous timestamp unreadable"

    return True, "cooldown expired"


def record_alert(
    state: dict[str, Any],
    index_key: str,
    timeframe: str,
    strategy: str,
    report: TradeReport,
    now_utc: Optional[datetime] = None,
) -> None:
    """Record a delivered alert in the deduplication state dict."""
    now = now_utc or datetime.now(timezone.utc)
    alerts = state.setdefault("alerts", {})
    alerts[make_alert_key(index_key, timeframe, strategy)] = {
        "signal": report.signal,
        "confidence": report.confidence,
        "spot": report.snapshot.last_close,
        "candle_timestamp": report.snapshot.last_timestamp,
        "sent_at": now.isoformat(),
    }


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=False)


def _strategy_badge(strategy: str) -> str:
    s = strategy.lower()
    if s == "scalp":
        return "⚡ SCALP"
    if s == "swing":
        return "📈 SWING"
    return "🧠 QUANT"


def format_telegram_message(
    report: TradeReport,
    *,
    data_source: str = "Yahoo Finance",
    scanned_at_ist: Optional[datetime] = None,
) -> str:
    """Format a TradeReport into a concise, mobile-friendly Telegram HTML alert."""
    snap = report.snapshot
    ts_ist = (scanned_at_ist or datetime.now(IST)).astimezone(IST).strftime("%Y-%m-%d %H:%M IST")

    if report.signal == "BUY":
        header = "🟢 <b>BUY SIGNAL</b>"
    elif report.signal == "SELL":
        header = "🔴 <b>SELL SIGNAL</b>"
    else:
        header = "⏸ <b>NO TRADE - WAIT</b>"

    lines = [
        f"{header} | <b>{_esc(snap.index_name)}</b> ({_esc(snap.timeframe)} · {_strategy_badge(report.strategy)})",
        f"Spot: <b>{snap.last_close:,.2f}</b> | Conf: <b>{_esc(report.confidence)}</b> | Regime: {_esc(report.market_regime)}",
        f"Candle: <code>{_esc(snap.last_timestamp)}</code> | Feed: {_esc(data_source)}",
    ]

    if report.execution and report.signal in ("BUY", "SELL"):
        ex = report.execution
        lines.extend(
            [
                "",
                "<b>Spot Plan</b>",
                f"• Entry: <b>{ex.entry_price:,.2f}</b>",
                f"• SL: <b>{ex.stop_loss:,.2f}</b> (Risk: {ex.risk_points:,.2f} pts)",
                f"• Target 1: <b>{ex.target_1:,.2f}</b> | Target 2: <b>{ex.target_2:,.2f}</b>",
            ]
        )
        if (
            ex.option_strike is not None
            and ex.option_type
            and ex.option_entry is not None
            and ex.option_sl is not None
            and ex.option_target_1 is not None
            and ex.option_target_2 is not None
        ):
            delta_txt = f" | Δ {ex.option_delta:.2f}" if ex.option_delta is not None else ""
            lines.extend(
                [
                    "",
                    f"<b>Options Plan ({ex.option_strike} {_esc(ex.option_type)})</b>",
                    f"• Entry: <b>{ex.option_entry:,.2f}</b> | SL: <b>{ex.option_sl:,.2f}</b>",
                    f"• T1: <b>{ex.option_target_1:,.2f}</b> | T2: <b>{ex.option_target_2:,.2f}</b>{delta_txt}",
                    f"• Pricing: {_esc(ex.option_pricing_source or 'Estimated')}",
                ]
            )
        else:
            lines.append(f"• Strike: {_esc(ex.options_strike_suggestion)}")

    vix_txt = f"{snap.vix:.2f}" if snap.vix is not None else "N/A"
    lines.extend(
        [
            "",
            "<b>Context</b>",
            f"• HTF: <b>{_esc(snap.htf_trend)}</b> | 9/21 EMA: {snap.ema_9:,.2f} / {snap.ema_21:,.2f} ({_esc(snap.ema_alignment)})",
            f"• RSI(14): {snap.rsi_14:.1f} | Vol: {snap.volume_ratio:.2f}x | ATR: {snap.atr_14:.2f} ({snap.atr_ratio:.2f}x) | VIX: {vix_txt}",
        ]
    )

    if snap.derivatives:
        deriv_parts = []
        if snap.derivatives.pcr is not None:
            deriv_parts.append(f"PCR {snap.derivatives.pcr:.2f}")
        if snap.derivatives.put_oi_wall is not None:
            deriv_parts.append(f"Put Wall {snap.derivatives.put_oi_wall:,.0f}")
        if snap.derivatives.call_oi_wall is not None:
            deriv_parts.append(f"Call Wall {snap.derivatives.call_oi_wall:,.0f}")
        if deriv_parts:
            lines.append(f"• Chain: {_esc(' | '.join(deriv_parts))}")

    lines.extend(
        [
            "",
            f"<b>Invalidation:</b> {_esc(report.invalidation_condition)}",
            f"<i>Scanned {ts_ist} · Educational quant alert — manage risk (1–2% max).</i>",
        ]
    )

    msg = "\n".join(lines)
    if len(msg) > TELEGRAM_MAX_LEN:
        return msg[: TELEGRAM_MAX_LEN - 3] + "..."
    return msg


def format_status_summary(
    results: list[tuple[str, str, str, TradeReport, str]],
    scanned_at_ist: Optional[datetime] = None,
) -> str:
    """Format a compact multi-timeframe summary message for manual test runs."""
    ts_ist = (scanned_at_ist or datetime.now(IST)).astimezone(IST).strftime("%Y-%m-%d %H:%M IST")
    lines = [
        "📊 <b>Multi-TF Index Scan Summary</b>",
        f"<i>{ts_ist}</i>",
        "",
    ]
    for index_key, strategy, timeframe, report, note in results:
        icon = "🟢" if report.signal == "BUY" else ("🔴" if report.signal == "SELL" else "⏸")
        lines.append(
            f"{icon} <b>{_esc(index_key)}</b> {_esc(timeframe)}·{_esc(strategy.upper())}: "
            f"{_esc(report.signal)} ({report.confidence} | {report.snapshot.last_close:,.2f} | {_esc(note)})"
        )
    msg = "\n".join(lines)
    if len(msg) > TELEGRAM_MAX_LEN:
        return msg[: TELEGRAM_MAX_LEN - 3] + "..."
    return msg


def send_telegram_message(
    bot_token: str,
    chat_id: str,
    text: str,
    *,
    client: Optional[httpx.Client] = None,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Send an HTML-formatted message via the Telegram Bot API."""
    url = f"https://api.telegram.org/bot{bot_token.strip()}/sendMessage"
    payload = {
        "chat_id": chat_id.strip(),
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    if client is not None:
        resp = client.post(url, json=payload, timeout=timeout)
    else:
        resp = httpx.post(url, json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    if not data.get("ok"):
        raise RuntimeError(f"Telegram API error: {data.get('description', data)}")
    return data


def load_index_bundles(
    index_key: str,
    timeframes: list[str],
    *,
    demo: Optional[str] = None,
    upstox_client: Optional[UpstoxClient] = None,
) -> tuple[dict[str, MarketBundle], Optional[DerivativesData], str]:
    """Fetch all required timeframes for an index once (Upstox batch first, Yahoo fallback)."""
    unique_tfs = list(dict.fromkeys(tf.lower() for tf in timeframes))
    if demo:
        bundles = {
            tf: generate_demo_bundle(index_key, timeframe=tf, scenario=demo)
            for tf in unique_tfs
        }
        return bundles, None, f"Demo ({demo})"

    if upstox_client is not None:
        try:
            resolve_upstox_instrument_key(index_key)
            bundles, derivatives = upstox_client.fetch_multi_timeframe_bundles(
                index_name=index_key,
                timeframes=unique_tfs,
                include_option_chain=True,
            )
            return bundles, derivatives, "Upstox v2 Live"
        except Exception as exc:
            print(f"[{index_key}] Upstox unavailable ({exc}); falling back to Yahoo Finance.")

    bundles = {}
    for tf in unique_tfs:
        bundles[tf] = fetch_live_market_data(index_name=index_key, timeframe=tf)
    return bundles, None, "Yahoo Finance"


def parse_indices(raw: str) -> list[str]:
    items = [part.strip().upper() for part in raw.split(",") if part.strip()]
    return items or list(DEFAULT_INDICES)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="15-minute Multi-Timeframe Index Trading Telegram Notifier"
    )
    parser.add_argument(
        "--indices",
        default=os.getenv("NOTIFY_INDICES", ",".join(DEFAULT_INDICES)),
        help="Comma-separated indices to scan (default: NIFTY50,BANKNIFTY,FINNIFTY,SENSEX)",
    )
    parser.add_argument(
        "--profiles",
        default=os.getenv("NOTIFY_PROFILES", DEFAULT_PROFILES),
        help=(
            "Comma-separated strategy:timeframe pairs to scan automatically "
            f"(default: {DEFAULT_PROFILES})"
        ),
    )
    parser.add_argument(
        "--timeframe",
        default=None,
        choices=sorted(VALID_TIMEFRAMES),
        help="Optional single-timeframe override (used with --strategy)",
    )
    parser.add_argument(
        "--strategy",
        default=None,
        choices=sorted(VALID_STRATEGIES),
        help="Optional single-strategy override (used with --timeframe)",
    )
    parser.add_argument(
        "--min-confidence",
        default=os.getenv("MIN_CONFIDENCE", "Medium"),
        choices=["Low", "Medium", "High"],
        help="Minimum confidence required for BUY/SELL alerts (default: Medium)",
    )
    parser.add_argument(
        "--cooldown-minutes",
        type=int,
        default=(
            int(os.getenv("SIGNAL_COOLDOWN_MINUTES"))
            if os.getenv("SIGNAL_COOLDOWN_MINUTES", "").strip()
            else None
        ),
        help=(
            "Optional global cooldown override in minutes; when omitted uses smart defaults "
            "(scalp 5m=30m, quant 15m=45m, swing 1h=120m, swing 1d=240m)"
        ),
    )
    parser.add_argument(
        "--state-file",
        type=Path,
        default=Path(os.getenv("NOTIFIER_STATE_FILE", str(DEFAULT_STATE_PATH))),
        help="Path to deduplication state JSON file",
    )
    parser.add_argument(
        "--send-wait",
        action="store_true",
        default=os.getenv("SEND_WAIT_ALERTS", "false").lower() == "true",
        help="Also send NO TRADE - WAIT alerts (subject to cooldown)",
    )
    parser.add_argument(
        "--send-test-summary",
        action="store_true",
        default=os.getenv("SEND_TEST_SUMMARY", "false").lower() == "true",
        help="Always send a compact summary message after scanning",
    )
    parser.add_argument(
        "--ignore-hours",
        action="store_true",
        default=os.getenv("IGNORE_MARKET_HOURS", "false").lower() == "true",
        help="Run even outside NSE regular trading hours (09:15-15:30 IST, Mon-Fri)",
    )
    parser.add_argument(
        "--demo",
        choices=["bullish", "bearish", "choppy"],
        default=None,
        help="Run offline with synthetic demo market data",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print Telegram messages instead of sending them",
    )
    return parser.parse_args()


def main() -> int:
    load_dotenv(Path(__file__).resolve().parent / ".env")
    args = parse_args()

    now_ist = datetime.now(IST)
    now_utc = now_ist.astimezone(timezone.utc)

    if not args.ignore_hours and not args.demo and not is_nse_market_open(now_ist):
        print(
            f"NSE market closed ({now_ist.strftime('%a %Y-%m-%d %H:%M IST')}). "
            "Skipping scan cleanly."
        )
        return 0

    bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not args.dry_run and (not bot_token or not chat_id):
        print("Error: TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID must be set (or pass --dry-run).")
        return 1

    if args.timeframe or args.strategy:
        profiles = [(args.strategy or "quant", args.timeframe or "15m")]
    else:
        profiles = parse_profiles(args.profiles)

    required_timeframes = list(dict.fromkeys(tf for _, tf in profiles))
    indices = parse_indices(args.indices)
    state = load_state(args.state_file)
    agent = IndexQuantAgent(use_llm=False)

    upstox_token = os.getenv("UPSTOX_ACCESS_TOKEN", "").strip()
    upstox_client: Optional[UpstoxClient] = None
    if upstox_token and not args.demo:
        try:
            upstox_client = UpstoxClient(upstox_token)
        except Exception as exc:
            print(f"Warning: Could not initialize Upstox client ({exc}); using Yahoo Finance.")

    sent_count = 0
    error_count = 0
    summary_rows: list[tuple[str, str, str, TradeReport, str]] = []

    try:
        for index_key in indices:
            try:
                bundles, derivatives, data_source = load_index_bundles(
                    index_key,
                    required_timeframes,
                    demo=args.demo,
                    upstox_client=upstox_client,
                )
            except Exception as exc:
                error_count += 1
                print(f"[{index_key}] Error loading market data: {exc}")
                continue

            for strategy, timeframe in profiles:
                try:
                    bundle = bundles[timeframe]
                    report = agent.evaluate(
                        bundle,
                        derivatives=derivatives,
                        strategy=strategy,
                    )
                    cooldown_mins = resolve_cooldown_minutes(
                        strategy,
                        timeframe,
                        override_minutes=args.cooldown_minutes,
                    )
                    send_flag, reason = should_send_report(
                        report,
                        index_key,
                        timeframe,
                        strategy,
                        state,
                        now_utc=now_utc,
                        cooldown_minutes=cooldown_mins,
                        min_confidence=args.min_confidence,
                        send_wait=args.send_wait,
                    )
                    print(
                        f"[{index_key} | {strategy}:{timeframe}] {report.signal} | "
                        f"Conf={report.confidence} | Spot={report.snapshot.last_close:,.2f} | "
                        f"Send={send_flag} ({reason})"
                    )
                    summary_rows.append((index_key, strategy, timeframe, report, "sent" if send_flag else reason))

                    if send_flag:
                        message = format_telegram_message(
                            report,
                            data_source=data_source,
                            scanned_at_ist=now_ist,
                        )
                        if args.dry_run:
                            print("\n--- DRY RUN TELEGRAM MESSAGE ---")
                            print(message)
                            print("--- END MESSAGE ---\n")
                        else:
                            send_telegram_message(bot_token, chat_id, message)
                        record_alert(state, index_key, timeframe, strategy, report, now_utc=now_utc)
                        sent_count += 1
                except Exception as exc:
                    error_count += 1
                    print(f"[{index_key} | {strategy}:{timeframe}] Error during scan: {exc}")

        if args.send_test_summary and summary_rows:
            summary_msg = format_status_summary(summary_rows, scanned_at_ist=now_ist)
            if args.dry_run:
                print("\n--- DRY RUN SUMMARY MESSAGE ---")
                print(summary_msg)
                print("--- END SUMMARY ---\n")
            else:
                send_telegram_message(bot_token, chat_id, summary_msg)
    finally:
        if upstox_client is not None:
            upstox_client.close()

    if not args.dry_run:
        save_state(args.state_file, state)

    print(
        f"Scan complete: {len(summary_rows)} analyzed, {sent_count} alerted, {error_count} errors."
    )
    if summary_rows == [] and error_count > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
