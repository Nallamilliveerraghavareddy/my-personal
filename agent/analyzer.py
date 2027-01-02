"""Core 5-Pillar Institutional Index Quantitative Analyst Engine."""

from __future__ import annotations

from typing import Optional
import pandas as pd

from agent.indicators import (
    compute_atr,
    compute_ema,
    compute_key_levels,
    compute_rsi,
    detect_htf_trend,
    detect_price_action_pattern,
    detect_rsi_divergence,
    detect_trap_and_chop,
)
from agent.llm_client import LLMClient
from agent.market_data import MarketBundle
from agent.models import (
    ConfidenceLevel,
    DerivativesData,
    ExecutionLevels,
    MacroContext,
    MarketRegime,
    SignalType,
    TechnicalSnapshot,
    TradeReport,
    TrendDirection,
)


class IndexQuantAgent:
    """Evaluates index market data across the 5 institutional pillars with strict risk controls."""

    def __init__(
        self,
        use_llm: bool = True,
        ollama_url: Optional[str] = None,
        ollama_model: Optional[str] = None,
    ) -> None:
        self.llm = (
            LLMClient(ollama_url=ollama_url, ollama_model=ollama_model)
            if use_llm
            else None
        )

    def build_snapshot(
        self,
        bundle: MarketBundle,
        derivatives: Optional[DerivativesData] = None,
        macro: Optional[MacroContext] = None,
    ) -> TechnicalSnapshot:
        """Compute a complete, non-repainting 5-pillar quantitative snapshot."""
        df = bundle.intraday_df
        close = df["Close"]

        # Pillar 1: Higher-Timeframe Trend & Institutional Levels
        htf_trend, htf_fast, htf_slow = detect_htf_trend(bundle.htf_df)
        key_levels = compute_key_levels(
            daily_df=bundle.daily_df,
            intraday_df=df,
            round_step=bundle.spec.round_level_step,
        )

        # Pillar 2: Intraday Momentum & Execution Setup
        ema_9_series = compute_ema(close, span=9)
        ema_21_series = compute_ema(close, span=21)
        ema_9_val = round(float(ema_9_series.iloc[-1]), 2)
        ema_21_val = round(float(ema_21_series.iloc[-1]), 2)
        last_close = round(float(close.iloc[-1]), 2)

        if ema_9_val > ema_21_val and last_close >= ema_9_val:
            ema_alignment: TrendDirection = "Bullish"
        elif ema_9_val < ema_21_val and last_close <= ema_9_val:
            ema_alignment = "Bearish"
        else:
            ema_alignment = "Sideways"

        prev_diff = float(ema_9_series.iloc[-2] - ema_21_series.iloc[-2])
        curr_diff = float(ema_9_series.iloc[-1] - ema_21_series.iloc[-1])
        if prev_diff <= 0 < curr_diff:
            ema_crossover = "bullish_cross"
        elif prev_diff >= 0 > curr_diff:
            ema_crossover = "bearish_cross"
        else:
            ema_crossover = "none"

        rsi_series = compute_rsi(close, period=14)
        rsi_val = round(float(rsi_series.iloc[-1]), 2)
        rsi_div = detect_rsi_divergence(df, rsi_series)

        vol_series = df["Volume"]
        vol_avg = float(vol_series.tail(20).mean())
        vol_last = float(vol_series.iloc[-1])
        # Some Yahoo Finance index feeds report 0 volume; handle gracefully as neutral 1.0x
        if vol_avg <= 0 or vol_last <= 0:
            volume_ratio = 1.0
        else:
            volume_ratio = round(vol_last / vol_avg, 2)

        pattern = detect_price_action_pattern(df, key_levels)

        # Pillar 3: Volatility & Trap Filtering
        atr_series = compute_atr(df, period=14)
        atr_val = round(float(atr_series.iloc[-1]), 2)
        atr_avg = float(atr_series.tail(20).mean())
        atr_ratio = round(atr_val / atr_avg, 2) if atr_avg > 0 else 1.0

        trap_detected, trap_reason, chop_detected, chop_reason = detect_trap_and_chop(
            df=df,
            ema_9=ema_9_series,
            ema_21=ema_21_series,
            atr=atr_series,
            key_levels=key_levels,
            volume_ratio=volume_ratio,
        )

        last_ts = str(df.index[-1])
        return TechnicalSnapshot(
            index_name=bundle.spec.display_name,
            timeframe=bundle.timeframe,
            last_close=last_close,
            last_timestamp=last_ts,
            htf_trend=htf_trend,
            htf_ema_fast=htf_fast,
            htf_ema_slow=htf_slow,
            key_levels=key_levels,
            ema_9=ema_9_val,
            ema_21=ema_21_val,
            ema_alignment=ema_alignment,
            ema_crossover=ema_crossover,
            rsi_14=rsi_val,
            rsi_divergence=rsi_div,
            volume_ratio=volume_ratio,
            price_action_pattern=pattern,
            atr_14=atr_val,
            atr_ratio=atr_ratio,
            vix=bundle.vix,
            trap_detected=trap_detected,
            trap_reason=trap_reason,
            chop_detected=chop_detected,
            chop_reason=chop_reason,
            derivatives=derivatives,
            macro=macro,
        )

    def _compute_option_plan(
        self,
        spot: float,
        spot_risk: float,
        direction: SignalType,
        strike_step: int,
        vix: Optional[float],
        derivatives: Optional[DerivativesData],
        prefer_itm: bool = False,
        rr_t1: float = 1.5,
        rr_t2: float = 2.5,
    ) -> dict[str, object]:
        """Compute strike suggestion plus Option Entry, SL, Target 1, and Target 2."""
        import math

        atm = int(round(spot / strike_step) * strike_step)
        opt_type = "CE" if direction == "BUY" else "PE"
        itm_1 = atm - strike_step if direction == "BUY" else atm + strike_step
        itm_2 = atm - 2 * strike_step if direction == "BUY" else atm + 2 * strike_step
        target_strike = itm_1 if prefer_itm else atm

        expiry_note = ""
        if derivatives and derivatives.is_expiry_today:
            expiry_note = f" | Expiry day today — use Next Weekly ({derivatives.next_expiry_date or 'Next Expiry'})"
        elif derivatives and derivatives.expiry_date:
            expiry_note = f" | Expiry: {derivatives.expiry_date}"

        if prefer_itm:
            suggestion = f"{itm_1} {opt_type} (1-strike ITM) or {itm_2} {opt_type} (2-strike ITM) / {atm} {opt_type} (ATM){expiry_note}"
        else:
            suggestion = f"{atm} {opt_type} (ATM) or {itm_1} {opt_type} (1-strike ITM) for higher delta{expiry_note}"

        quote = None
        selected_strike = target_strike
        if derivatives and derivatives.option_quotes:
            quote = derivatives.option_quotes.get(f"{target_strike}_{opt_type}") or derivatives.option_quotes.get(f"{atm}_{opt_type}")
            if quote is None:
                matching = [q for q in derivatives.option_quotes.values() if q.option_type == opt_type and q.ltp > 0]
                if matching:
                    quote = min(matching, key=lambda q: abs(q.strike - target_strike))
            if quote is not None:
                selected_strike = int(round(quote.strike))

        if quote is not None and quote.ltp > 0:
            opt_entry = round(float(quote.ltp), 2)
            raw_delta = abs(float(quote.delta)) if quote.delta is not None else (0.60 if prefer_itm else 0.50)
            eff_delta = round(min(max(raw_delta, 0.25), 0.85), 2)
            pricing_source = "Live Upstox LTP"
        else:
            sigma = (vix / 100.0) if (vix and vix > 0) else 0.14
            base_prem = max(spot * sigma * math.sqrt(3.0 / 252.0) * 0.4, 25.0)
            opt_entry = round(base_prem + (strike_step * 0.65 if prefer_itm else 0.0), 2)
            eff_delta = 0.60 if prefer_itm else 0.50
            pricing_source = "Estimated (connect Upstox for live LTP)"

        delta_risk = spot_risk * eff_delta
        min_opt_risk = max(opt_entry * 0.06, 2.5)
        max_opt_risk = max(opt_entry * 0.35, min_opt_risk)
        opt_risk = round(min(max(delta_risk, min_opt_risk), max_opt_risk), 2)

        opt_sl = round(max(1.0, opt_entry - opt_risk), 2)
        actual_risk = max(opt_entry - opt_sl, 1.0)
        opt_t1 = round(opt_entry + actual_risk * rr_t1, 2)
        opt_t2 = round(opt_entry + actual_risk * rr_t2, 2)

        return {
            "options_strike_suggestion": suggestion,
            "option_strike": selected_strike,
            "option_type": opt_type,
            "option_instrument_key": quote.instrument_key if quote else None,
            "option_trading_symbol": quote.trading_symbol if quote else None,
            "option_lot_size": quote.lot_size if quote else None,
            "option_expiry": derivatives.expiry_date if derivatives else None,
            "option_entry": opt_entry,
            "option_sl": opt_sl,
            "option_target_1": opt_t1,
            "option_target_2": opt_t2,
            "option_delta": eff_delta,
            "option_pricing_source": pricing_source,
        }

    def _evaluate_scalp(
        self,
        bundle: MarketBundle,
        snap: TechnicalSnapshot,
        derivatives: Optional[DerivativesData],
        macro: Optional[MacroContext],
    ) -> TradeReport:
        """Intraday Options Scalper (3m / 5m) with strict 9-EMA stretch, round-number, and squeeze trap filters."""
        df = bundle.intraday_df
        kl = snap.key_levels
        entry = snap.last_close
        today_str = str(df.index[-1])[:10]
        today_df = df[[str(idx).startswith(today_str) for idx in df.index]]
        if today_df.empty:
            today_df = df.tail(25)
        day_high = round(float(today_df["High"].max()), 2)
        day_low = round(float(today_df["Low"].min()), 2)

        # Scalp-specific trap checks
        dist_from_ema9 = abs(entry - snap.ema_9)
        stretched = dist_from_ema9 > max(snap.atr_14 * 1.25, entry * 0.0025)
        round_step = 500 if bundle.spec.strike_step == 50 else (1000 if bundle.spec.strike_step >= 100 else 50)
        nearest_major = round(entry / round_step) * round_step
        near_round = abs(entry - nearest_major) <= max(snap.atr_14 * 0.45, entry * 0.0012)
        low_vol_squeeze = snap.atr_ratio < 0.72

        trap_warnings: list[str] = []
        if stretched:
            trap_warnings.append(
                f"STRETCHED FROM 9 EMA: Spot ({entry:,.2f}) is {dist_from_ema9:.1f} pts ({dist_from_ema9 / max(snap.atr_14, 1):.1f}x ATR) away from 9 EMA ({snap.ema_9:,.2f}) — wait for pullback."
            )
        if near_round:
            trap_warnings.append(
                f"MAJOR ROUND NUMBER PROXIMITY: Spot is within {abs(entry - nearest_major):.1f} pts of psychological level {nearest_major:,.0f} — watch for rejection/stop-hunt."
            )
        if low_vol_squeeze:
            trap_warnings.append(
                f"LOW-VOLATILITY SQUEEZE: ATR ratio is {snap.atr_ratio:.2f}x (<0.72x) — option premiums risk theta burn."
            )
        if snap.chop_detected:
            trap_warnings.append(snap.chop_reason)
        if snap.trap_detected:
            trap_warnings.append(snap.trap_reason)

        regime: MarketRegime = "Range-Bound Chop" if (low_vol_squeeze or snap.chop_detected) else (
            "Volatile Breakout" if snap.atr_ratio >= 1.2 else "Trending"
        )

        signal: SignalType = "NO TRADE - WAIT"
        action_label = "NO TRADE (Choppy/Trap)"
        confidence: ConfidenceLevel = "Low"
        execution: Optional[ExecutionLevels] = None

        hard_veto = low_vol_squeeze or snap.chop_detected or snap.trap_detected or stretched or (
            macro is not None and macro.high_impact_imminent
        )

        if not hard_veto and snap.ema_alignment in ("Bullish", "Bearish"):
            direction: SignalType = "BUY" if snap.ema_alignment == "Bullish" else "SELL"
            if (direction == "BUY" and snap.rsi_14 < 76) or (direction == "SELL" and snap.rsi_14 > 24):
                signal = direction
                action_label = "BUY CALL (CE)" if direction == "BUY" else "BUY PUT (PE)"
                score = int(snap.ema_crossover != "none") + int(snap.volume_ratio >= 1.15) + int(snap.htf_trend == snap.ema_alignment) + int(not near_round)
                confidence = "High" if score >= 3 else ("Medium" if score >= 2 else "Low")

                # Tight scalping SL and quick momentum targets (1:1.2 and 1:2.0)
                tight_risk = round(max(snap.atr_14 * 0.85, entry * 0.0009), 2)
                if direction == "BUY":
                    swing_sl = float(df["Low"].tail(5).min()) - snap.atr_14 * 0.1
                    stop_loss = round(max(swing_sl, entry - tight_risk * 1.4), 2)
                    risk = round(max(entry - stop_loss, tight_risk * 0.7), 2)
                    stop_loss = round(entry - risk, 2)
                    t1 = round(entry + risk * 1.2, 2)
                    t2 = round(entry + risk * 2.0, 2)
                    trigger_text = f"Spot breaks & holds above {entry:,.2f} on {snap.timeframe} candle with 9 EMA ({snap.ema_9:,.2f}) support"
                else:
                    swing_sl = float(df["High"].tail(5).max()) + snap.atr_14 * 0.1
                    stop_loss = round(min(swing_sl, entry + tight_risk * 1.4), 2)
                    risk = round(max(stop_loss - entry, tight_risk * 0.7), 2)
                    stop_loss = round(entry + risk, 2)
                    t1 = round(entry - risk * 1.2, 2)
                    t2 = round(entry - risk * 2.0, 2)
                    trigger_text = f"Spot breaks & holds below {entry:,.2f} on {snap.timeframe} candle with 9 EMA ({snap.ema_9:,.2f}) resistance"

                opt_plan = self._compute_option_plan(
                    spot=entry,
                    spot_risk=risk,
                    direction=direction,
                    strike_step=bundle.spec.strike_step,
                    vix=snap.vix,
                    derivatives=derivatives,
                    prefer_itm=True,
                    rr_t1=1.2,
                    rr_t2=2.0,
                )
                execution = ExecutionLevels(
                    entry_trigger=trigger_text,
                    entry_price=entry,
                    stop_loss=stop_loss,
                    target_1=t1,
                    target_2=t2,
                    risk_points=risk,
                    **opt_plan,
                )

        trap_summary = " | ".join(trap_warnings) if trap_warnings else "No scalp trap detected: price is near 9 EMA, clear of major round-number resistance, and volatility is healthy."
        expiry_rule = (
            f"Today is expiry day — shifted to **Next Weekly Expiry ({derivatives.next_expiry_date or 'Next Weekly'})** to avoid rapid theta decay."
            if (derivatives and derivatives.is_expiry_today)
            else f"Current Weekly Expiry ({derivatives.expiry_date if derivatives and derivatives.expiry_date else 'Nearest Weekly'}) — ITM 1–2 strikes for fast delta."
        )

        md_lines = [
            f"## 1. Action Signal: {action_label}",
            f"- **Asset & Timeframe:** {snap.index_name} | {snap.timeframe} (Intraday Options Scalper)",
            f"- **Confidence:** {confidence} | **Spot:** {entry:,.2f} | **Day H/L:** {day_high:,.2f} / {day_low:,.2f} | **PDC:** {kl.pdc:,.2f}",
            f"- **EMA & Momentum:** 9 EMA {snap.ema_9:,.2f} / 21 EMA {snap.ema_21:,.2f} ({snap.ema_alignment}, cross: {snap.ema_crossover}) | RSI {snap.rsi_14:.1f} | ATR {snap.atr_14:.2f} ({snap.atr_ratio:.2f}x) | VIX {snap.vix if snap.vix is not None else 'N/A'}",
            "",
            "## 2. Strike Selection",
        ]
        if execution:
            md_lines.extend([
                f"- **Recommended Strike:** {execution.options_strike_suggestion}",
                f"- **Expiry Rule:** {expiry_rule}",
                f"- **Option Strike Plan ({execution.option_strike} {execution.option_type} — {execution.option_pricing_source}):** Entry {execution.option_entry:,.2f} | Strict SL {execution.option_sl:,.2f} | Target 1 {execution.option_target_1:,.2f} (1:1.2) | Target 2 {execution.option_target_2:,.2f} (1:2.0) [Delta ~{execution.option_delta:.2f}]",
                "",
                "## 3. Exact Spot Levels",
                f"- **Entry Trigger:** {execution.entry_trigger}",
                f"- **Strict Stop-Loss:** {execution.stop_loss:,.2f} (Tight scalp risk: {execution.risk_points:,.2f} pts)",
                f"- **Target 1 (Quick Scalp):** {execution.target_1:,.2f} (1:1.2 R:R)",
                f"- **Target 2 (Momentum Extension):** {execution.target_2:,.2f} (1:2.0 R:R)",
            ])
        else:
            md_lines.extend([
                "- **Strike Selection:** Stand aside — no ITM/ATM option entry while scalp trap or chop filter is active.",
                "",
                "## 3. Exact Spot Levels",
                f"- **No Active Scalp:** Wait for clean break above Day High ({day_high:,.2f}) or below Day Low ({day_low:,.2f}) with rising ATR.",
            ])

        md_lines.extend([
            "",
            "## 4. Scalp Trap Check",
            f"- {trap_summary}",
            "- **Risk Rule:** Risk max 1–2% per scalp; exit immediately if the next candle closes back across the 9 EMA.",
        ])

        return TradeReport(
            signal=signal,
            strategy="scalp",
            index_and_timeframe=f"{snap.index_name} | {snap.timeframe} (Scalp)",
            confidence=confidence,
            market_regime=regime,
            execution=execution,
            trend_and_structure=f"Scalp EMA status: 9 EMA {snap.ema_9:,.2f} vs 21 EMA {snap.ema_21:,.2f} ({snap.ema_alignment}); Day H/L {day_high:,.2f}/{day_low:,.2f}.",
            momentum_and_volatility=f"RSI {snap.rsi_14:.1f}, ATR {snap.atr_14:.2f} ({snap.atr_ratio:.2f}x), VIX {snap.vix or 'N/A'}.",
            trap_check=trap_summary,
            macro_sentiment_alignment=f"PCR {derivatives.pcr}" if (derivatives and derivatives.pcr is not None) else "Live intraday scalp feed.",
            invalidation_condition=f"Candle close beyond {execution.stop_loss:,.2f} or loss of 9 EMA ({snap.ema_9:,.2f})." if execution else "Stand aside until trap clears.",
            strategy_markdown="\n".join(md_lines),
            snapshot=snap,
        )

    def _evaluate_swing(
        self,
        bundle: MarketBundle,
        snap: TechnicalSnapshot,
        derivatives: Optional[DerivativesData],
        macro: Optional[MacroContext],
    ) -> TradeReport:
        """Swing Trader & Positional Derivatives Strategist (1h / Daily) using 21/50 EMA and structural S/R."""
        df = bundle.intraday_df
        daily = bundle.daily_df
        close = df["Close"]
        entry = snap.last_close

        ema_21 = round(float(compute_ema(close, span=21).iloc[-1]), 2)
        ema_50 = round(float(compute_ema(close, span=50).iloc[-1]), 2)
        weekly_high = round(float(daily["High"].tail(5).max()), 2)
        weekly_low = round(float(daily["Low"].tail(5).min()), 2)
        major_res = round(float(df["High"].tail(20).max()), 2)
        major_sup = round(float(df["Low"].tail(20).min()), 2)

        # Determine swing structure
        prev_high = float(df["High"].tail(12).iloc[:6].max())
        curr_high = float(df["High"].tail(6).max())
        prev_low = float(df["Low"].tail(12).iloc[:6].min())
        curr_low = float(df["Low"].tail(6).min())

        if curr_high > prev_high and curr_low > prev_low:
            structure = "Higher High / Higher Low (Bullish Continuation)"
        elif curr_high < prev_high and curr_low < prev_low:
            structure = "Lower High / Lower Low (Bearish Continuation)"
        elif abs(entry - ema_21) <= snap.atr_14 * 0.65:
            structure = "Pullback to 21 EMA Dynamic Support/Resistance"
        else:
            structure = "Consolidation / Flag Structure"

        signal: SignalType = "NO TRADE - WAIT"
        bias_label = "Wait for Pullback"
        confidence: ConfidenceLevel = "Low"
        execution: Optional[ExecutionLevels] = None
        regime: MarketRegime = "Trending" if abs(ema_21 - ema_50) / max(entry, 1) > 0.004 else "Range-Bound Chop"

        bullish_align = ema_21 > ema_50 and entry >= ema_21
        bearish_align = ema_21 < ema_50 and entry <= ema_21
        overextended_bull = bullish_align and (entry - ema_21) > snap.atr_14 * 2.2
        overextended_bear = bearish_align and (ema_21 - entry) > snap.atr_14 * 2.2

        if bullish_align and not overextended_bull and snap.rsi_14 < 74:
            signal = "BUY"
            bias_label = "Bullish"
        elif bearish_align and not overextended_bear and snap.rsi_14 > 26:
            signal = "SELL"
            bias_label = "Bearish"

        high_vix = snap.vix is not None and snap.vix >= 18.0
        is_stock = bundle.spec.asset_type == "stock"

        if signal in ("BUY", "SELL"):
            score = int(snap.volume_ratio >= 1.1) + int(regime == "Trending") + int("Continuation" in structure or "Pullback" in structure)
            confidence = "High" if score >= 3 else ("Medium" if score >= 2 else "Low")

            entry_zone_low = round(entry - snap.atr_14 * 0.3, 2)
            entry_zone_high = round(entry + snap.atr_14 * 0.3, 2)
            swing_risk = round(max(snap.atr_14 * 1.5, entry * 0.006), 2)

            if signal == "BUY":
                closing_sl = round(min(ema_21 - snap.atr_14 * 0.35, entry - swing_risk), 2)
                risk = round(max(entry - closing_sl, swing_risk), 2)
                closing_sl = round(entry - risk, 2)
                t1 = round(max(major_res, entry + risk * 1.8), 2)
                t2 = round(entry + risk * 3.0, 2)
                spread_note = " — **High VIX (>18): prefer a Bull Call Spread** to reduce Vega/theta drag." if high_vix else ""
            else:
                closing_sl = round(max(ema_21 + snap.atr_14 * 0.35, entry + swing_risk), 2)
                risk = round(max(closing_sl - entry, swing_risk), 2)
                closing_sl = round(entry + risk, 2)
                t1 = round(min(major_sup, entry - risk * 1.8), 2)
                t2 = round(entry - risk * 3.0, 2)
                spread_note = " — **High VIX (>18): prefer a Bear Put Spread** to reduce Vega/theta drag." if high_vix else ""

            opt_plan = self._compute_option_plan(
                spot=entry,
                spot_risk=risk,
                direction=signal,
                strike_step=bundle.spec.strike_step,
                vix=snap.vix,
                derivatives=derivatives,
                prefer_itm=True,
                rr_t1=1.8,
                rr_t2=3.0,
            )
            if is_stock:
                instrument_rec = (
                    f"Equity Cash entry OR Monthly Expiry ITM {opt_plan['option_strike']} {opt_plan['option_type']} "
                    f"(protects against short-term time decay){spread_note}"
                )
            else:
                instrument_rec = (
                    f"Next Weekly or Monthly Expiry — {opt_plan['option_strike']} {opt_plan['option_type']} "
                    f"(ATM / 1-strike ITM){spread_note}"
                )
            opt_plan["options_strike_suggestion"] = instrument_rec

            execution = ExecutionLevels(
                entry_trigger=f"Entry Zone: {entry_zone_low:,.2f} – {entry_zone_high:,.2f} on {snap.timeframe} close",
                entry_price=entry,
                stop_loss=closing_sl,
                target_1=t1,
                target_2=t2,
                risk_points=risk,
                **opt_plan,
            )

        overnight_notes: list[str] = []
        if macro and macro.scheduled_events:
            overnight_notes.append(f"Scheduled catalysts: {', '.join(macro.scheduled_events)}.")
        if macro and macro.global_cues:
            overnight_notes.append(f"Global cues: {macro.global_cues}.")
        if high_vix:
            overnight_notes.append(f"Elevated India VIX ({snap.vix:.2f}) increases overnight gap risk — hedge with spreads.")
        if not overnight_notes:
            overnight_notes.append(
                "Verify upcoming quarterly earnings, RBI MPC policy dates, and US CPI/FOMC releases before holding naked overnight options; size for potential 1–1.5% overnight gap."
            )

        md_lines = [
            f"## 1. Swing Bias: {bias_label}",
            f"- **Asset & Timeframe:** {snap.index_name} | {snap.timeframe} (Swing & Positional)",
            f"- **Trend & Indicators:** 21 EMA {ema_21:,.2f} vs. 50 EMA {ema_50:,.2f} | RSI(14) {snap.rsi_14:.1f} | Breakout Vol {snap.volume_ratio:.2f}x | VIX {snap.vix if snap.vix is not None else 'N/A'}",
            f"- **Swing Structure:** {structure} | **Weekly H/L:** {weekly_high:,.2f} / {weekly_low:,.2f} | **Major Swing S/R:** {major_sup:,.2f} / {major_res:,.2f}",
            "",
            "## 2. Instrument & Strike Selection",
        ]
        if execution:
            md_lines.extend([
                f"- **Instrument Plan:** {execution.options_strike_suggestion}",
                f"- **Option Strike Plan ({execution.option_strike} {execution.option_type} — {execution.option_pricing_source}):** Entry {execution.option_entry:,.2f} | SL {execution.option_sl:,.2f} | Target 1 {execution.option_target_1:,.2f} (1:1.8) | Target 2 {execution.option_target_2:,.2f} (1:3.0) [Delta ~{execution.option_delta:.2f}]",
                "",
                "## 3. Positional Levels",
                f"- **Entry Zone:** {execution.entry_trigger}",
                f"- **Closing-Basis Stop-Loss:** {execution.stop_loss:,.2f} ({snap.timeframe} candle close invalidates trend; risk {execution.risk_points:,.2f} pts)",
                f"- **Swing Target 1:** {execution.target_1:,.2f}",
                f"- **Swing Target 2:** {execution.target_2:,.2f}",
            ])
        else:
            reason = "Price is extended too far from 21 EMA — wait for pullback." if (overextended_bull or overextended_bear) else "21/50 EMA trend is not cleanly aligned — wait for structure confirmation."
            md_lines.extend([
                f"- **Stand Aside:** {reason}",
                "",
                "## 3. Positional Levels",
                f"- **Watchlist Pullback Zone:** Around 21 EMA ({ema_21:,.2f}) | Major Support {major_sup:,.2f} / Resistance {major_res:,.2f}",
            ])

        md_lines.extend([
            "",
            "## 4. Overnight Risk Check",
            f"- {' '.join(overnight_notes)}",
        ])

        return TradeReport(
            signal=signal,
            strategy="swing",
            index_and_timeframe=f"{snap.index_name} | {snap.timeframe} (Swing)",
            confidence=confidence,
            market_regime=regime,
            execution=execution,
            trend_and_structure=f"21 EMA {ema_21:,.2f} / 50 EMA {ema_50:,.2f}; {structure}; Weekly H/L {weekly_high:,.2f}/{weekly_low:,.2f}.",
            momentum_and_volatility=f"RSI {snap.rsi_14:.1f}, Vol {snap.volume_ratio:.2f}x, VIX {snap.vix or 'N/A'}.",
            trap_check="Overextended from 21 EMA — wait for pullback." if (overextended_bull or overextended_bear) else "Structure clean for positional holding.",
            macro_sentiment_alignment=" ".join(overnight_notes),
            invalidation_condition=f"{snap.timeframe} candle close beyond {execution.stop_loss:,.2f}." if execution else "Wait for pullback toward 21 EMA.",
            strategy_markdown="\n".join(md_lines),
            snapshot=snap,
        )

    def evaluate(
        self,
        bundle: MarketBundle,
        derivatives: Optional[DerivativesData] = None,
        macro: Optional[MacroContext] = None,
        strategy: str = "quant",
    ) -> TradeReport:
        """Run deterministic scoring for quant, scalp, or swing strategy and build a TradeReport."""
        snap = self.build_snapshot(bundle, derivatives=derivatives, macro=macro)
        if strategy == "scalp":
            return self._evaluate_scalp(bundle, snap, derivatives, macro)
        if strategy == "swing":
            return self._evaluate_swing(bundle, snap, derivatives, macro)
        df = bundle.intraday_df
        kl = snap.key_levels

        # Determine market regime
        if snap.chop_detected:
            regime: MarketRegime = "Range-Bound Chop"
        elif snap.atr_ratio >= 1.25 and snap.volume_ratio >= 1.25:
            regime = "Volatile Breakout"
        else:
            regime = "Trending"

        # Capital preservation gates (force NO TRADE - WAIT)
        veto_reasons: list[str] = []
        if snap.chop_detected:
            veto_reasons.append(snap.chop_reason)
        if snap.trap_detected:
            veto_reasons.append(snap.trap_reason)
        if macro and macro.high_impact_imminent:
            veto_reasons.append("High-impact macro event is imminent—avoid pre-event whipsaw risk.")
        if snap.htf_trend == "Sideways" and regime != "Volatile Breakout":
            veto_reasons.append("Higher-timeframe trend is Sideways without decisive breakout volume.")
        if snap.htf_trend != snap.ema_alignment:
            veto_reasons.append(
                f"Timeframe conflict: HTF trend is {snap.htf_trend} while intraday 9/21 EMA alignment is {snap.ema_alignment}."
            )

        signal: SignalType = "NO TRADE - WAIT"
        confidence: ConfidenceLevel = "Low"
        execution: Optional[ExecutionLevels] = None

        if not veto_reasons and snap.htf_trend in ("Bullish", "Bearish"):
            direction: SignalType = "BUY" if snap.htf_trend == "Bullish" else "SELL"

            # Check RSI extremes and opposing divergences
            if direction == "BUY" and (snap.rsi_14 >= 78.0 or snap.rsi_divergence == "bearish"):
                veto_reasons.append(
                    f"Bullish entry filtered: RSI({snap.rsi_14}) is overextended or showing bearish divergence."
                )
            elif direction == "SELL" and (snap.rsi_14 <= 22.0 or snap.rsi_divergence == "bullish"):
                veto_reasons.append(
                    f"Bearish entry filtered: RSI({snap.rsi_14}) is oversold or showing bullish divergence."
                )
            else:
                signal = direction
                score = 0
                if snap.volume_ratio >= 1.2:
                    score += 1
                if snap.atr_ratio >= 1.0:
                    score += 1
                if (direction == "BUY" and 52 <= snap.rsi_14 <= 70) or (
                    direction == "SELL" and 30 <= snap.rsi_14 <= 48
                ):
                    score += 1
                if derivatives and derivatives.pcr is not None:
                    if (direction == "BUY" and derivatives.pcr >= 1.05) or (
                        direction == "SELL" and derivatives.pcr <= 0.85
                    ):
                        score += 1
                if snap.price_action_pattern not in ("Indecisive / Inside Consolidation", "Insufficient bars"):
                    score += 1

                confidence = "High" if score >= 4 else ("Medium" if score >= 2 else "Low")

                # Calculate non-repainting entry, SL, T1 (1:1.5), T2 (1:2.5)
                recent_swing_low = float(df["Low"].tail(8).min())
                recent_swing_high = float(df["High"].tail(8).max())
                entry = snap.last_close
                min_risk = max(snap.atr_14 * 1.1, entry * 0.0012)

                if direction == "BUY":
                    swing_sl = recent_swing_low - snap.atr_14 * 0.2
                    atr_sl = entry - snap.atr_14 * 1.5
                    stop_loss = round(min(swing_sl, entry - min_risk, max(atr_sl, swing_sl)), 2)
                    risk = round(max(entry - stop_loss, min_risk), 2)
                    stop_loss = round(entry - risk, 2)
                    t1 = round(entry + risk * 1.5, 2)
                    t2 = round(entry + risk * 2.5, 2)
                    trigger_text = (
                        f"Buy on confirmed {snap.timeframe} close above {entry:,.2f} "
                        f"(retest of 9 EMA at {snap.ema_9:,.2f} offers tighter entry)"
                    )
                else:
                    swing_sl = recent_swing_high + snap.atr_14 * 0.2
                    atr_sl = entry + snap.atr_14 * 1.5
                    stop_loss = round(max(swing_sl, entry + min_risk, min(atr_sl, swing_sl)), 2)
                    risk = round(max(stop_loss - entry, min_risk), 2)
                    stop_loss = round(entry + risk, 2)
                    t1 = round(entry - risk * 1.5, 2)
                    t2 = round(entry - risk * 2.5, 2)
                    trigger_text = (
                        f"Sell on confirmed {snap.timeframe} close below {entry:,.2f} "
                        f"(pullback toward 9 EMA at {snap.ema_9:,.2f} offers tighter entry)"
                    )

                opt_plan = self._compute_option_plan(
                    spot=entry,
                    spot_risk=risk,
                    direction=direction,
                    strike_step=bundle.spec.strike_step,
                    vix=snap.vix,
                    derivatives=derivatives,
                )

                execution = ExecutionLevels(
                    entry_trigger=trigger_text,
                    entry_price=entry,
                    stop_loss=stop_loss,
                    target_1=t1,
                    target_2=t2,
                    risk_points=risk,
                    **opt_plan,
                )

        # Build concise, grounded Pillar rationales
        trend_rationale = (
            f"Higher-timeframe structure is **{snap.htf_trend}** (HTF EMAs {snap.htf_ema_fast:,.2f} / "
            f"{snap.htf_ema_slow:,.2f}); price ({snap.last_close:,.2f}) sits vs. PDH {kl.pdh:,.2f}, "
            f"PDL {kl.pdl:,.2f}, and CPR {kl.cpr_bc:,.2f}–{kl.cpr_tc:,.2f} (width {kl.cpr_width_pct:.2f}%). "
            f"Intraday 9 EMA ({snap.ema_9:,.2f}) vs. 21 EMA ({snap.ema_21:,.2f}) is {snap.ema_alignment} "
            f"with latest candle showing {snap.price_action_pattern}."
        )

        vix_str = f"VIX at {snap.vix:.2f}" if snap.vix is not None else "VIX unavailable"
        momentum_rationale = (
            f"RSI(14) is {snap.rsi_14:.1f} (divergence: {snap.rsi_divergence}), "
            f"volume is {snap.volume_ratio:.2f}x 20-bar average, and ATR(14) is {snap.atr_14:,.2f} pts "
            f"({snap.atr_ratio:.2f}x average); {vix_str}."
        )

        if veto_reasons:
            trap_check = " | ".join(veto_reasons)
        else:
            trap_check = f"{snap.trap_reason} {snap.chop_reason}"

        sentiment_parts: list[str] = []
        if derivatives:
            if derivatives.pcr is not None:
                sentiment_parts.append(f"PCR {derivatives.pcr:.2f}")
            if derivatives.put_oi_wall is not None or derivatives.call_oi_wall is not None:
                sentiment_parts.append(
                    f"OI walls: Put support {derivatives.put_oi_wall or 'N/A'} / Call resistance {derivatives.call_oi_wall or 'N/A'}"
                )
            if derivatives.fii_net_crore is not None or derivatives.dii_net_crore is not None:
                sentiment_parts.append(
                    f"Flows: FII {derivatives.fii_net_crore if derivatives.fii_net_crore is not None else 'N/A'}, "
                    f"DII {derivatives.dii_net_crore if derivatives.dii_net_crore is not None else 'N/A'}"
                )
            if derivatives.notes:
                sentiment_parts.append(derivatives.notes)
        if macro:
            if macro.scheduled_events:
                sentiment_parts.append(f"Scheduled events: {', '.join(macro.scheduled_events)}")
            if macro.global_cues:
                sentiment_parts.append(f"Global cues: {macro.global_cues}")
        macro_sentiment = (
            "; ".join(sentiment_parts)
            if sentiment_parts
            else "No derivatives chain or macro catalyst inputs supplied—analysis is price/volatility driven."
        )

        if signal == "BUY" and execution:
            invalidation = (
                f"Setup invalidates before entry if a {snap.timeframe} candle closes below 21 EMA "
                f"({snap.ema_21:,.2f}) or breaks below {execution.stop_loss:,.2f}."
            )
        elif signal == "SELL" and execution:
            invalidation = (
                f"Setup invalidates before entry if a {snap.timeframe} candle closes above 21 EMA "
                f"({snap.ema_21:,.2f}) or reclaims {execution.stop_loss:,.2f}."
            )
        else:
            invalidation = (
                f"Wait for a clean {snap.timeframe} breakout and retest above PDH ({kl.pdh:,.2f}) "
                f"or breakdown below PDL ({kl.pdl:,.2f}) with >1.2x volume and aligned HTF trend."
            )

        return TradeReport(
            signal=signal,
            index_and_timeframe=f"{snap.index_name} | {snap.timeframe}",
            confidence=confidence,
            market_regime=regime,
            execution=execution,
            trend_and_structure=trend_rationale,
            momentum_and_volatility=momentum_rationale,
            trap_check=trap_check,
            macro_sentiment_alignment=macro_sentiment,
            invalidation_condition=invalidation,
            snapshot=snap,
        )

    def analyze(
        self,
        bundle: MarketBundle,
        derivatives: Optional[DerivativesData] = None,
        macro: Optional[MacroContext] = None,
        strategy: str = "quant",
    ) -> tuple[TradeReport, str]:
        """Run full analysis and return (structured TradeReport, final Markdown output)."""
        report = self.evaluate(bundle, derivatives=derivatives, macro=macro, strategy=strategy)
        if self.llm and self.llm.is_configured:
            llm_markdown = self.llm.generate_analysis(report)
            if llm_markdown:
                return report, llm_markdown
        return report, report.to_markdown()
