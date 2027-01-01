"""Automated Long-Term Stock Research Agent (India NSE + US Equities).

Runs on GitHub Actions (weekly schedule + on-demand manual trigger):
- Researches a curated universe of liquid Indian (NSE) and US quality compounders via Yahoo Finance.
- Scores every stock out of 100 across 4 institutional pillars:
    1. Quality & Growth (40 pts): ROE, Revenue Growth, Earnings Growth, Operating Margin / Debt safety.
    2. Valuation & Analyst Upside (25 pts): Forward P/E, PEG, and Analyst Mean Target upside.
    3. Long-Term Technical Structure (25 pts): 50/200 DMA trend, RSI accumulation zone, 52W high structure.
    4. Momentum & Consensus (10 pts): Recommendation consensus + recent news catalyst check.
- Computes Accumulation Zone, Structural Stop/Invalidation level, and 12-24M Target for each top pick.
- Optionally enriches each pick with a concise AI thesis if GEMINI_API_KEY is set (works 100% without it).
- Publishes formatted Telegram briefings (auto-chunked < 4096 chars with retries) and saves Markdown under reports/.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

IST = ZoneInfo("Asia/Kolkata")
REPORTS_DIR = Path(__file__).resolve().parent / "reports"

# =============================================================================
# Curated Long-Term Research Universe — Add/Remove Tickers Here
# =============================================================================
INDIA_UNIVERSE: list[dict[str, str]] = [
    {"ticker": "RELIANCE.NS", "name": "Reliance Industries", "sector": "Energy & Digital"},
    {"ticker": "TCS.NS", "name": "TCS", "sector": "IT Services"},
    {"ticker": "HDFCBANK.NS", "name": "HDFC Bank", "sector": "Banking"},
    {"ticker": "ICICIBANK.NS", "name": "ICICI Bank", "sector": "Banking"},
    {"ticker": "INFY.NS", "name": "Infosys", "sector": "IT Services"},
    {"ticker": "LT.NS", "name": "Larsen & Toubro", "sector": "Infra & Capex"},
    {"ticker": "BHARTIARTL.NS", "name": "Bharti Airtel", "sector": "Telecom"},
    {"ticker": "SUNPHARMA.NS", "name": "Sun Pharma", "sector": "Pharma"},
    {"ticker": "M&M.NS", "name": "Mahindra & Mahindra", "sector": "Auto"},
    {"ticker": "TITAN.NS", "name": "Titan Company", "sector": "Consumer"},
    {"ticker": "BAJFINANCE.NS", "name": "Bajaj Finance", "sector": "NBFC"},
    {"ticker": "HAL.NS", "name": "Hindustan Aeronautics", "sector": "Defense"},
    {"ticker": "BEL.NS", "name": "Bharat Electronics", "sector": "Defense"},
    {"ticker": "TRENT.NS", "name": "Trent", "sector": "Retail"},
    {"ticker": "KOTAKBANK.NS", "name": "Kotak Mahindra Bank", "sector": "Banking"},
    {"ticker": "MARUTI.NS", "name": "Maruti Suzuki", "sector": "Auto"},
    {"ticker": "SBIN.NS", "name": "State Bank of India", "sector": "Banking"},
    {"ticker": "ITC.NS", "name": "ITC", "sector": "FMCG"},
]

US_UNIVERSE: list[dict[str, str]] = [
    {"ticker": "AAPL", "name": "Apple", "sector": "Consumer Tech"},
    {"ticker": "MSFT", "name": "Microsoft", "sector": "Cloud & AI"},
    {"ticker": "NVDA", "name": "NVIDIA", "sector": "Semiconductors"},
    {"ticker": "GOOGL", "name": "Alphabet", "sector": "AI & Search"},
    {"ticker": "AMZN", "name": "Amazon", "sector": "Cloud & E-Commerce"},
    {"ticker": "META", "name": "Meta Platforms", "sector": "Digital Ads & AI"},
    {"ticker": "AVGO", "name": "Broadcom", "sector": "Semiconductors"},
    {"ticker": "LLY", "name": "Eli Lilly", "sector": "Healthcare"},
    {"ticker": "JPM", "name": "JPMorgan Chase", "sector": "Banking"},
    {"ticker": "V", "name": "Visa", "sector": "Payments"},
    {"ticker": "COST", "name": "Costco", "sector": "Retail"},
    {"ticker": "AMD", "name": "AMD", "sector": "Semiconductors"},
]

FINANCIAL_SECTORS = {"Banking", "NBFC", "Financial Services"}


def load_local_env() -> None:
    env_path = Path(__file__).resolve().parent / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip().strip('"').strip("'")
        if v:
            os.environ.setdefault(k.strip(), v)


def _safe_float(val, default: float | None = None) -> float | None:
    try:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return default
        return float(val)
    except Exception:
        return default


def _compute_daily_rsi(series: pd.Series, length: int = 14) -> float:
    delta = series.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1 / length, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1 / length, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    val = rsi.iloc[-1]
    return float(val) if pd.notna(val) else 50.0


def _extract_latest_headline(news_items: list | None) -> str:
    if not news_items:
        return ""
    for item in news_items[:3]:
        if not isinstance(item, dict):
            continue
        title = item.get("title") or (item.get("content") or {}).get("title")
        if title and isinstance(title, str):
            return title.strip()
    return ""


# =============================================================================
# Quantitative Research & Scoring Engine (100-Point Institutional Model)
# =============================================================================
def score_stock(meta: dict[str, str], info: dict, hist: pd.DataFrame, news: list | None, market: str) -> dict | None:
    if hist is None or len(hist) < 60:
        return None

    close_s = hist["Close"].dropna()
    if len(close_s) < 60:
        return None

    price = _safe_float(info.get("currentPrice")) or float(close_s.iloc[-1])
    if not price or price <= 0:
        return None

    dma50 = float(close_s.tail(50).mean())
    dma200 = float(close_s.tail(200).mean()) if len(close_s) >= 200 else float(close_s.mean())
    rsi14 = _compute_daily_rsi(close_s, 14)
    high_52w = _safe_float(info.get("fiftyTwoWeekHigh")) or float(close_s.tail(252).max())
    pct_from_52w = ((price - high_52w) / high_52w) * 100.0 if high_52w > 0 else 0.0
    ret_6m = ((price / float(close_s.iloc[-126])) - 1.0) * 100.0 if len(close_s) >= 126 else 0.0

    roe = _safe_float(info.get("returnOnEquity"))
    rev_g = _safe_float(info.get("revenueGrowth"))
    earn_g = _safe_float(info.get("earningsGrowth"))
    op_margin = _safe_float(info.get("operatingMargins"))
    de_ratio = _safe_float(info.get("debtToEquity"))
    fwd_pe = _safe_float(info.get("forwardPE"))
    trail_pe = _safe_float(info.get("trailingPE"))
    pe = fwd_pe or trail_pe
    peg = _safe_float(info.get("pegRatio"))
    analyst_target = _safe_float(info.get("targetMeanPrice"))
    rec_key = str(info.get("recommendationKey") or "").lower()

    # 1. Quality & Growth (40 pts)
    q_score = 0.0
    if roe is not None:
        q_score += 12 if roe >= 0.20 else 9 if roe >= 0.15 else 6 if roe >= 0.11 else 2 if roe > 0 else 0
    else:
        q_score += 5
    if rev_g is not None:
        q_score += 10 if rev_g >= 0.15 else 7 if rev_g >= 0.08 else 4 if rev_g >= 0.03 else 0
    else:
        q_score += 4
    if earn_g is not None:
        q_score += 10 if earn_g >= 0.15 else 7 if earn_g >= 0.08 else 4 if earn_g > 0 else 0
    else:
        q_score += 4
    if meta["sector"] in FINANCIAL_SECTORS:
        q_score += 8 if (op_margin is not None and op_margin >= 0.25) else 5
    else:
        if de_ratio is not None:
            q_score += 8 if de_ratio <= 40 else 5 if de_ratio <= 100 else 2 if de_ratio <= 180 else 0
        else:
            q_score += 4

    # 2. Valuation & Analyst Upside (25 pts)
    v_score = 0.0
    if pe is not None and pe > 0:
        v_score += 12 if pe <= 22 else 9 if pe <= 32 else 6 if pe <= 45 else 3 if pe <= 65 else 0
    else:
        v_score += 5
    if peg is not None and peg > 0:
        v_score += 5 if peg <= 1.5 else 3 if peg <= 2.3 else 1
    else:
        v_score += 2
    analyst_upside_pct = ((analyst_target / price) - 1.0) * 100.0 if (analyst_target and analyst_target > 0) else None
    if analyst_upside_pct is not None:
        v_score += 8 if analyst_upside_pct >= 15 else 6 if analyst_upside_pct >= 8 else 3 if analyst_upside_pct >= 0 else 0
    else:
        v_score += 4

    # 3. Long-Term Technical Structure (25 pts)
    t_score = 0.0
    if price > dma200:
        t_score += 10
    elif price >= dma200 * 0.96:
        t_score += 5
    if 42.0 <= rsi14 <= 66.0:
        t_score += 8
    elif 35.0 <= rsi14 < 42.0:
        t_score += 6
    else:
        t_score += 2
    if -18.0 <= pct_from_52w <= -2.0:
        t_score += 4
    elif pct_from_52w > -2.0:
        t_score += 3
    if ret_6m > 5.0:
        t_score += 3
    elif ret_6m >= 0:
        t_score += 2

    # 4. Consensus & Catalyst Momentum (10 pts)
    c_score = 0.0
    if rec_key in ("strong_buy", "buy"):
        c_score += 7
    elif rec_key == "hold":
        c_score += 4
    else:
        c_score += 3
    if dma50 > dma200:
        c_score += 3

    total_score = round(min(q_score + v_score + t_score + c_score, 100.0), 1)
    rating = "STRONG ACCUMULATE" if total_score >= 76 else "ACCUMULATE" if total_score >= 65 else "WATCHLIST"

    zone_low = round(min(price * 0.97, max(dma50, dma200) * 0.99), 2)
    zone_high = round(price * 1.015, 2)
    if zone_low >= zone_high:
        zone_low = round(price * 0.95, 2)

    structural_sl = round(min(dma200 * 0.94, price * 0.85), 2)

    growth_est = min(max((earn_g or rev_g or 0.12), 0.10), 0.25)
    fundamental_target = price * (1.0 + growth_est * 1.25)
    if analyst_target and analyst_target > price * 1.05:
        target_12m = round(0.6 * analyst_target + 0.4 * fundamental_target, 2)
    else:
        target_12m = round(fundamental_target, 2)
    upside_pct = round(((target_12m / price) - 1.0) * 100.0, 1)

    headline = _extract_latest_headline(news)

    thesis_parts = []
    if roe is not None:
        thesis_parts.append(f"ROE {roe*100:.1f}%")
    if rev_g is not None:
        thesis_parts.append(f"Rev growth {rev_g*100:+.1f}% YoY")
    if pe is not None:
        thesis_parts.append(f"P/E {pe:.1f}x")
    trend_txt = "above 200-DMA uptrend" if price > dma200 else "near 200-DMA base"
    thesis = f"{meta['sector']} leader ({', '.join(thesis_parts)}) trading {trend_txt} ({pct_from_52w:+.1f}% vs 52W high)."

    return {
        "ticker": meta["ticker"],
        "name": meta["name"],
        "sector": meta["sector"],
        "market": market,
        "currency": "₹" if market == "INDIA" else "$",
        "price": round(price, 2),
        "dma50": round(dma50, 2),
        "dma200": round(dma200, 2),
        "rsi14": round(rsi14, 1),
        "pct_from_52w": round(pct_from_52w, 1),
        "roe_pct": round(roe * 100.0, 1) if roe is not None else None,
        "rev_growth_pct": round(rev_g * 100.0, 1) if rev_g is not None else None,
        "earn_growth_pct": round(earn_g * 100.0, 1) if earn_g is not None else None,
        "pe": round(pe, 1) if pe is not None else None,
        "score": total_score,
        "rating": rating,
        "zone_low": zone_low,
        "zone_high": zone_high,
        "structural_sl": structural_sl,
        "target_12m": target_12m,
        "upside_pct": upside_pct,
        "headline": headline,
        "thesis": thesis,
    }


def research_universe(universe: list[dict[str, str]], market: str) -> list[dict]:
    results: list[dict] = []
    for meta in universe:
        try:
            tk = yf.Ticker(meta["ticker"])
            hist = tk.history(period="1y", interval="1d", auto_adjust=True)
            info = tk.info or {}
            news = getattr(tk, "news", None) or []
            scored = score_stock(meta, info, hist, news, market)
            if scored:
                results.append(scored)
                print(f"[{market}] {scored['name']} ({scored['ticker']}): Score={scored['score']}/100 ({scored['rating']})")
        except Exception as exc:
            print(f"[{market}] Skipping {meta['ticker']}: {exc}", file=sys.stderr)
        time.sleep(0.25)
    return sorted(results, key=lambda r: r["score"], reverse=True)


def enrich_with_gemini_thesis(picks: list[dict]) -> None:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or not picks:
        return
    try:
        summary_rows = [
            {
                "ticker": p["ticker"],
                "name": p["name"],
                "sector": p["sector"],
                "price": p["price"],
                "roe_pct": p["roe_pct"],
                "rev_growth_pct": p["rev_growth_pct"],
                "pe": p["pe"],
                "score": p["score"],
                "headline": p["headline"],
            }
            for p in picks
        ]
        prompt = (
            "You are a senior equity research analyst. For each stock in the JSON below, write ONE concise, "
            "objective 1-sentence long-term investment thesis (max 24 words) grounded strictly in the provided metrics "
            "and headline, noting any key valuation or execution watchpoint. Return ONLY a JSON object mapping ticker -> thesis string.\n\n"
            + json.dumps(summary_rows)
        )
        resp = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}",
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"responseMimeType": "application/json", "temperature": 0.2},
            },
            timeout=25,
        )
        resp.raise_for_status()
        text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        mapping = json.loads(text)
        if isinstance(mapping, dict):
            for p in picks:
                if p["ticker"] in mapping and isinstance(mapping[p["ticker"]], str):
                    p["thesis"] = mapping[p["ticker"]].strip()
    except Exception as exc:
        print(f"Gemini thesis enrichment skipped (using quantitative thesis): {exc}")


# =============================================================================
# Report Generation (Markdown Archive + Auto-Chunked Telegram Briefing)
# =============================================================================
def build_markdown_report(india_picks: list[dict], us_picks: list[dict], run_dt: datetime) -> str:
    lines = [
        f"# Long-Term Stock Research Report — {run_dt.strftime('%Y-%m-%d')}",
        f"*Generated automatically on {run_dt.strftime('%Y-%m-%d %H:%M IST')} | Horizon: 12–24 Months*",
        "",
    ]

    for title, picks in [("🇮🇳 Top Indian Long-Term Picks (NSE)", india_picks), ("🇺🇸 Top US Long-Term Picks (NYSE / NASDAQ)", us_picks)]:
        if not picks:
            continue
        lines.append(f"## {title}")
        lines.append("")
        lines.append("| Rank | Stock | Sector | Score | Price | Buy Zone | 12–24M Target (Upside) | Support/SL | ROE | P/E |")
        lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
        for i, p in enumerate(picks, 1):
            c = p["currency"]
            roe_s = f"{p['roe_pct']}%" if p["roe_pct"] is not None else "N/A"
            pe_s = f"{p['pe']}x" if p["pe"] is not None else "N/A"
            lines.append(
                f"| {i} | **{p['name']}** (`{p['ticker']}`) | {p['sector']} | **{p['score']}/100** ({p['rating']}) | "
                f"{c}{p['price']:.2f} | {c}{p['zone_low']:.2f}–{c}{p['zone_high']:.2f} | "
                f"{c}{p['target_12m']:.2f} (+{p['upside_pct']}%) | {c}{p['structural_sl']:.2f} | {roe_s} | {pe_s} |"
            )
        lines.append("")
        for i, p in enumerate(picks, 1):
            lines.append(f"**{i}. {p['name']} ({p['ticker']})** — {p['thesis']}")
            if p["headline"]:
                lines.append(f"   - *Recent Catalyst:* {p['headline']}")
        lines.append("")

    lines.append("*Disclaimer: Automated quantitative research for educational purposes only. Not SEBI/SEC-registered investment advice.*")
    return "\n".join(lines) + "\n"


def format_telegram_market_briefs(title: str, picks: list[dict], run_dt: datetime, max_chars: int = 3800) -> list[str]:
    """Build one or more Telegram HTML messages guaranteed to stay under Telegram's 4096-char limit."""
    header = (
        f"🏛️ <b>{html.escape(title)}</b>\n"
        f"📅 <b>Research Date:</b> {run_dt.strftime('%d %b %Y')} | ⏳ <b>Horizon:</b> 12–24 Months\n\n"
    )
    footer = "\n\n⚠️ <i>Automated quantitative research for educational use only. Not SEBI/SEC-registered investment advice.</i>"

    messages: list[str] = []
    current_blocks: list[str] = []
    part = 1

    for i, p in enumerate(picks, 1):
        c = html.escape(p["currency"])
        roe_s = f"{p['roe_pct']}%" if p["roe_pct"] is not None else "N/A"
        pe_s = f"{p['pe']}x" if p["pe"] is not None else "N/A"
        rev_s = f"{p['rev_growth_pct']:+.1f}%" if p["rev_growth_pct"] is not None else "N/A"
        badge = "🌟" if p["rating"] == "STRONG ACCUMULATE" else "✅"
        block = (
            f"<b>{i}. {badge} {html.escape(p['name'])}</b> (<code>{html.escape(p['ticker'])}</code>) — <b>{p['score']}/100</b>\n"
            f"• <b>CMP:</b> {c}{p['price']:.2f} | <b>Buy Zone:</b> {c}{p['zone_low']:.2f}–{c}{p['zone_high']:.2f}\n"
            f"• <b>12–24M Target:</b> {c}{p['target_12m']:.2f} <i>(+{p['upside_pct']}%)</i> | <b>Support/SL:</b> {c}{p['structural_sl']:.2f}\n"
            f"• <b>Quality:</b> ROE {roe_s} | Rev {rev_s} | P/E {pe_s}\n"
            f"• <i>{html.escape(p['thesis'])}</i>"
        )
        prefix = header if part == 1 else f"🏛️ <b>{html.escape(title)} (Part {part})</b>\n\n"
        candidate = prefix + "\n\n".join(current_blocks + [block]) + footer
        if current_blocks and len(candidate) > max_chars:
            messages.append(prefix + "\n\n".join(current_blocks))
            part += 1
            current_blocks = [block]
        else:
            current_blocks.append(block)

    if current_blocks:
        final_prefix = header if part == 1 else f"🏛️ <b>{html.escape(title)} (Part {part})</b>\n\n"
        messages.append(final_prefix + "\n\n".join(current_blocks) + footer)
    return messages


def send_telegram_message(text_html: str, retries: int = 3) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = (os.getenv("LONG_TERM_TELEGRAM_CHAT_ID", "") or os.getenv("TELEGRAM_CHAT_ID", "")).strip()
    if not token or not chat_id:
        raise RuntimeError("Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID environment variable.")

    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                json={
                    "chat_id": chat_id,
                    "text": text_html,
                    "parse_mode": "HTML",
                    "disable_web_page_preview": True,
                },
                timeout=20,
            )
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(1.5 * attempt)
                continue
            resp.raise_for_status()
            data = resp.json()
            if not data.get("ok"):
                raise RuntimeError(f"Telegram API error: {data}")
            return
        except Exception as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"Telegram sendMessage failed after {retries} attempts: {last_exc}")


def main() -> None:
    load_local_env()
    parser = argparse.ArgumentParser(description="Automated Long-Term Stock Research Agent.")
    parser.add_argument(
        "--market",
        choices=["BOTH", "INDIA", "US"],
        default=os.getenv("RESEARCH_MARKET", "BOTH").strip().upper(),
        help="Which market universe to research.",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=int(os.getenv("TOP_N_PER_MARKET", "5")),
        help="Number of top-ranked long-term stocks per market.",
    )
    parser.add_argument("--no-telegram", action="store_true", help="Save Markdown report only without sending Telegram.")
    args = parser.parse_args()

    run_dt = datetime.now(IST)
    india_picks: list[dict] = []
    us_picks: list[dict] = []

    if args.market in ("BOTH", "INDIA"):
        india_all = research_universe(INDIA_UNIVERSE, "INDIA")
        india_picks = india_all[: max(1, args.top)]
        enrich_with_gemini_thesis(india_picks)

    if args.market in ("BOTH", "US"):
        us_all = research_universe(US_UNIVERSE, "US")
        us_picks = us_all[: max(1, args.top)]
        enrich_with_gemini_thesis(us_picks)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    md = build_markdown_report(india_picks, us_picks, run_dt)
    dated_path = REPORTS_DIR / f"long_term_research_{run_dt.strftime('%Y-%m-%d')}.md"
    latest_path = REPORTS_DIR / "LATEST_RESEARCH.md"
    dated_path.write_text(md, encoding="utf-8")
    latest_path.write_text(md, encoding="utf-8")
    print(f"Saved research report to {dated_path} and {latest_path}")

    if not args.no_telegram:
        if india_picks:
            for msg in format_telegram_market_briefs("🇮🇳 LONG-TERM STOCK RESEARCH — INDIA (NSE)", india_picks, run_dt):
                send_telegram_message(msg)
                time.sleep(0.5)
            print("Sent India long-term research briefing to Telegram.")
        if us_picks:
            for msg in format_telegram_market_briefs("🇺🇸 LONG-TERM STOCK RESEARCH — US EQUITIES", us_picks, run_dt):
                send_telegram_message(msg)
                time.sleep(0.5)
            print("Sent US long-term research briefing to Telegram.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Research agent error: {exc}", file=sys.stderr)
        sys.exit(1)
