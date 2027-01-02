"""Typed data models for the Institutional Index Quantitative Analyst Agent."""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


SignalType = Literal["BUY", "SELL", "NO TRADE - WAIT"]
StrategyMode = Literal["quant", "scalp", "swing"]
ConfidenceLevel = Literal["High", "Medium", "Low"]
MarketRegime = Literal["Trending", "Volatile Breakout", "Range-Bound Chop"]
TrendDirection = Literal["Bullish", "Bearish", "Sideways"]


class IndexSpec(BaseModel):
    """Metadata and ticker configuration for a supported market index or F&O stock."""

    key: str
    display_name: str
    ticker: str
    vix_ticker: str
    strike_step: int = 50
    round_level_step: int = 100
    currency: str = "INR"
    asset_type: Literal["index", "stock"] = "index"


SUPPORTED_INDICES: dict[str, IndexSpec] = {
    "NIFTY50": IndexSpec(
        key="NIFTY50",
        display_name="Nifty 50",
        ticker="^NSEI",
        vix_ticker="^INDIAVIX",
        strike_step=50,
        round_level_step=500,
        currency="INR",
        asset_type="index",
    ),
    "BANKNIFTY": IndexSpec(
        key="BANKNIFTY",
        display_name="Bank Nifty",
        ticker="^NSEBANK",
        vix_ticker="^INDIAVIX",
        strike_step=100,
        round_level_step=1000,
        currency="INR",
        asset_type="index",
    ),
    "S&P500": IndexSpec(
        key="S&P500",
        display_name="S&P 500",
        ticker="^GSPC",
        vix_ticker="^VIX",
        strike_step=5,
        round_level_step=50,
        currency="USD",
        asset_type="index",
    ),
    "SPX": IndexSpec(
        key="SPX",
        display_name="S&P 500",
        ticker="^GSPC",
        vix_ticker="^VIX",
        strike_step=5,
        round_level_step=50,
        currency="USD",
        asset_type="index",
    ),
    "FINNIFTY": IndexSpec(
        key="FINNIFTY",
        display_name="Fin Nifty",
        ticker="NIFTY_FIN_SERVICE.NS",
        vix_ticker="^INDIAVIX",
        strike_step=50,
        round_level_step=500,
        currency="INR",
        asset_type="index",
    ),
    "MIDCPNIFTY": IndexSpec(
        key="MIDCPNIFTY",
        display_name="Midcap Nifty",
        ticker="NIFTY_MID_SELECT.NS",
        vix_ticker="^INDIAVIX",
        strike_step=25,
        round_level_step=500,
        currency="INR",
        asset_type="index",
    ),
    "SENSEX": IndexSpec(
        key="SENSEX",
        display_name="BSE Sensex",
        ticker="^BSESN",
        vix_ticker="^INDIAVIX",
        strike_step=100,
        round_level_step=1000,
        currency="INR",
        asset_type="index",
    ),
    "BANKEX": IndexSpec(
        key="BANKEX",
        display_name="BSE Bankex",
        ticker="BSE-BANK.BO",
        vix_ticker="^INDIAVIX",
        strike_step=100,
        round_level_step=1000,
        currency="INR",
        asset_type="index",
    ),
    "RELIANCE": IndexSpec(
        key="RELIANCE",
        display_name="Reliance Industries",
        ticker="RELIANCE.NS",
        vix_ticker="^INDIAVIX",
        strike_step=20,
        round_level_step=50,
        currency="INR",
        asset_type="stock",
    ),
    "HDFCBANK": IndexSpec(
        key="HDFCBANK",
        display_name="HDFC Bank",
        ticker="HDFCBANK.NS",
        vix_ticker="^INDIAVIX",
        strike_step=10,
        round_level_step=50,
        currency="INR",
        asset_type="stock",
    ),
    "ICICIBANK": IndexSpec(
        key="ICICIBANK",
        display_name="ICICI Bank",
        ticker="ICICIBANK.NS",
        vix_ticker="^INDIAVIX",
        strike_step=20,
        round_level_step=50,
        currency="INR",
        asset_type="stock",
    ),
    "INFY": IndexSpec(
        key="INFY",
        display_name="Infosys",
        ticker="INFY.NS",
        vix_ticker="^INDIAVIX",
        strike_step=20,
        round_level_step=50,
        currency="INR",
        asset_type="stock",
    ),
    "SBIN": IndexSpec(
        key="SBIN",
        display_name="State Bank of India",
        ticker="SBIN.NS",
        vix_ticker="^INDIAVIX",
        strike_step=10,
        round_level_step=50,
        currency="INR",
        asset_type="stock",
    ),
    "TCS": IndexSpec(
        key="TCS",
        display_name="TCS",
        ticker="TCS.NS",
        vix_ticker="^INDIAVIX",
        strike_step=50,
        round_level_step=100,
        currency="INR",
        asset_type="stock",
    ),
    "LT": IndexSpec(
        key="LT",
        display_name="Larsen & Toubro",
        ticker="LT.NS",
        vix_ticker="^INDIAVIX",
        strike_step=50,
        round_level_step=100,
        currency="INR",
        asset_type="stock",
    ),
    "AXISBANK": IndexSpec(
        key="AXISBANK",
        display_name="Axis Bank",
        ticker="AXISBANK.NS",
        vix_ticker="^INDIAVIX",
        strike_step=20,
        round_level_step=50,
        currency="INR",
        asset_type="stock",
    ),
    "BHARTIARTL": IndexSpec(
        key="BHARTIARTL",
        display_name="Bharti Airtel",
        ticker="BHARTIARTL.NS",
        vix_ticker="^INDIAVIX",
        strike_step=20,
        round_level_step=50,
        currency="INR",
        asset_type="stock",
    ),
    "TATAMOTORS": IndexSpec(
        key="TATAMOTORS",
        display_name="Tata Motors",
        ticker="TATAMOTORS.NS",
        vix_ticker="^INDIAVIX",
        strike_step=5,
        round_level_step=25,
        currency="INR",
        asset_type="stock",
    ),
    "M&M": IndexSpec(
        key="M&M",
        display_name="Mahindra & Mahindra",
        ticker="M&M.NS",
        vix_ticker="^INDIAVIX",
        strike_step=50,
        round_level_step=100,
        currency="INR",
        asset_type="stock",
    ),
    "SUNPHARMA": IndexSpec(
        key="SUNPHARMA",
        display_name="Sun Pharma",
        ticker="SUNPHARMA.NS",
        vix_ticker="^INDIAVIX",
        strike_step=20,
        round_level_step=50,
        currency="INR",
        asset_type="stock",
    ),
    "MARUTI": IndexSpec(
        key="MARUTI",
        display_name="Maruti Suzuki",
        ticker="MARUTI.NS",
        vix_ticker="^INDIAVIX",
        strike_step=100,
        round_level_step=500,
        currency="INR",
        asset_type="stock",
    ),
}


class OptionQuote(BaseModel):
    """Live option contract quote, tradable key, lot size, and greeks for a specific strike."""

    strike: float
    option_type: Literal["CE", "PE"]
    ltp: float
    instrument_key: Optional[str] = None
    trading_symbol: Optional[str] = None
    lot_size: Optional[int] = None
    delta: Optional[float] = None
    iv: Optional[float] = None
    oi: Optional[float] = None


class DerivativesData(BaseModel):
    """Optional derivatives & institutional flow inputs (Pillar 4)."""

    pcr: Optional[float] = Field(default=None, description="Put-Call Ratio (OI based)")
    call_oi_wall: Optional[float] = Field(default=None, description="Major Call writing resistance strike")
    put_oi_wall: Optional[float] = Field(default=None, description="Major Put writing support strike")
    fii_net_crore: Optional[float] = Field(default=None, description="FII net cash flow (INR Cr or USD M)")
    dii_net_crore: Optional[float] = Field(default=None, description="DII net cash flow (INR Cr or USD M)")
    notes: Optional[str] = Field(default=None, description="Additional options chain notes")
    expiry_date: Optional[str] = Field(default=None, description="Nearest option expiry date")
    next_expiry_date: Optional[str] = Field(default=None, description="Next weekly/monthly expiry date")
    is_expiry_today: bool = Field(default=False, description="True if today is the current expiry day")
    option_quotes: dict[str, OptionQuote] = Field(
        default_factory=dict,
        description="Map of '<int_strike>_<CE|PE>' to live option quote (LTP, delta, IV, OI)",
    )


class MacroContext(BaseModel):
    """Optional macro news & scheduled event catalysts (Pillar 5)."""

    scheduled_events: list[str] = Field(default_factory=list, description="High-impact scheduled events today")
    global_cues: Optional[str] = Field(default=None, description="Global index cues (e.g., GIFT Nifty, US futures)")
    high_impact_imminent: bool = Field(
        default=False,
        description="Set true if a major central bank / CPI / jobs print is imminent within the next 30-60 minutes",
    )


class KeyLevels(BaseModel):
    """Institutional reference levels computed from higher-timeframe data."""

    pdh: float
    pdl: float
    pdc: float
    cpr_pivot: float
    cpr_bc: float
    cpr_tc: float
    cpr_width_pct: float
    swing_high: float
    swing_low: float
    nearest_round_above: float
    nearest_round_below: float


class TechnicalSnapshot(BaseModel):
    """Structured quantitative snapshot across all 5 analytical pillars."""

    index_name: str
    timeframe: str
    last_close: float
    last_timestamp: str
    htf_trend: TrendDirection
    htf_ema_fast: float
    htf_ema_slow: float
    key_levels: KeyLevels
    ema_9: float
    ema_21: float
    ema_alignment: TrendDirection
    ema_crossover: Literal["bullish_cross", "bearish_cross", "none"]
    rsi_14: float
    rsi_divergence: Literal["bullish", "bearish", "none"]
    volume_ratio: float
    price_action_pattern: str
    atr_14: float
    atr_ratio: float
    vix: Optional[float] = None
    trap_detected: bool
    trap_reason: str
    chop_detected: bool
    chop_reason: str
    derivatives: Optional[DerivativesData] = None
    macro: Optional[MacroContext] = None


class ExecutionLevels(BaseModel):
    """Actionable spot and options-strike execution levels when signal is BUY or SELL."""

    entry_trigger: str
    entry_price: float
    stop_loss: float
    target_1: float
    target_2: float
    risk_points: float
    options_strike_suggestion: str
    option_strike: Optional[int] = None
    option_type: Optional[Literal["CE", "PE"]] = None
    option_instrument_key: Optional[str] = None
    option_trading_symbol: Optional[str] = None
    option_lot_size: Optional[int] = None
    option_expiry: Optional[str] = None
    option_entry: Optional[float] = None
    option_sl: Optional[float] = None
    option_target_1: Optional[float] = None
    option_target_2: Optional[float] = None
    option_delta: Optional[float] = None
    option_pricing_source: Optional[str] = None


class TradeReport(BaseModel):
    """Complete structured output matching the 4-section analytical format."""

    signal: SignalType
    strategy: StrategyMode = "quant"
    index_and_timeframe: str
    confidence: ConfidenceLevel
    market_regime: MarketRegime
    execution: Optional[ExecutionLevels] = None
    trend_and_structure: str
    momentum_and_volatility: str
    trap_check: str
    macro_sentiment_alignment: str
    invalidation_condition: str
    risk_warning: str = (
        "Follow strict position sizing: never risk more than 1–2% of total trading capital on any single trade. "
        "No setup guarantees profits; wait for closed-candle confirmation before entering."
    )
    strategy_markdown: Optional[str] = None
    snapshot: TechnicalSnapshot

    def to_markdown(self) -> str:
        """Render strictly in the 4-section institutional or strategy-specific format."""
        if self.strategy_markdown:
            return self.strategy_markdown
        lines = [
            f"## 1. Trade Signal: {self.signal}",
            f"- **Index & Timeframe:** {self.index_and_timeframe}",
            f"- **Confidence Level:** {self.confidence}",
            f"- **Market Regime:** {self.market_regime}",
            "",
            "## 2. Trade Execution Levels (If BUY or SELL)",
        ]
        if self.execution and self.signal in ("BUY", "SELL"):
            lines.extend([
                f"- **Entry Trigger:** {self.execution.entry_trigger}",
                f"- **Spot Stop-Loss (SL):** {self.execution.stop_loss:,.2f} (Risk: {self.execution.risk_points:,.2f} pts)",
                f"- **Spot Target 1 (Conservative):** {self.execution.target_1:,.2f} (1:1.5 R:R)",
                f"- **Spot Target 2 (Extended):** {self.execution.target_2:,.2f} (1:2.5 R:R)",
                f"- **Options Strike Suggestion:** {self.execution.options_strike_suggestion}",
            ])
            if (
                self.execution.option_strike is not None
                and self.execution.option_type
                and self.execution.option_entry is not None
                and self.execution.option_sl is not None
                and self.execution.option_target_1 is not None
                and self.execution.option_target_2 is not None
            ):
                lines.append(
                    f"- **Strike Price Plan ({self.execution.option_strike} {self.execution.option_type} — {self.execution.option_pricing_source}):** "
                    f"Entry {self.execution.option_entry:,.2f} | "
                    f"SL {self.execution.option_sl:,.2f} | "
                    f"Target 1 {self.execution.option_target_1:,.2f} (1:1.5) | "
                    f"Target 2 {self.execution.option_target_2:,.2f} (1:2.5) "
                    f"[Delta ~{self.execution.option_delta:.2f}]"
                )
        else:
            lines.append("- **No Active Trade:** Capital preservation mode active—stand aside until structure, momentum, and volume align.")

        lines.extend([
            "",
            "## 3. Detailed Technical & Fundamental Rationale",
            f"- **Trend & Structure:** {self.trend_and_structure}",
            f"- **Momentum & Volatility:** {self.momentum_and_volatility}",
            f"- **Trap Check:** {self.trap_check}",
            f"- **Macro/Sentiment Alignment:** {self.macro_sentiment_alignment}",
            "",
            "## 4. Invalidation & Risk Warning",
            f"- **Invalidation:** {self.invalidation_condition}",
            f"- **Risk Warning:** {self.risk_warning}",
        ])
        return "\n".join(lines)
