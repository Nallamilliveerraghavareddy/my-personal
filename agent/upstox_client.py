"""Upstox API v2 client for live Indian index candles, India VIX, and option chain metrics."""

from __future__ import annotations

from datetime import date, timedelta
import threading
import time
from typing import Any, Optional
from urllib.parse import quote
import httpx
import pandas as pd

from agent.market_data import MarketBundle, _aggregate_bars, resolve_index_spec
from agent.models import DerivativesData, OptionQuote


UPSTOX_API_BASE = "https://api.upstox.com/v2"

UPSTOX_INSTRUMENT_KEYS: dict[str, str] = {
    "NIFTY50": "NSE_INDEX|Nifty 50",
    "BANKNIFTY": "NSE_INDEX|Nifty Bank",
    "FINNIFTY": "NSE_INDEX|Nifty Fin Service",
    "MIDCPNIFTY": "NSE_INDEX|NIFTY MID SELECT",
    "SENSEX": "BSE_INDEX|SENSEX",
    "BANKEX": "BSE_INDEX|BANKEX",
    "INDIAVIX": "NSE_INDEX|India VIX",
    "RELIANCE": "NSE_EQ|INE002A01018",
    "HDFCBANK": "NSE_EQ|INE040A01034",
    "ICICIBANK": "NSE_EQ|INE090A01021",
    "INFY": "NSE_EQ|INE009A01021",
    "SBIN": "NSE_EQ|INE062A01020",
    "TCS": "NSE_EQ|INE467B01029",
    "LT": "NSE_EQ|INE018A01030",
    "AXISBANK": "NSE_EQ|INE238A01034",
    "BHARTIARTL": "NSE_EQ|INE397D01024",
    "TATAMOTORS": "NSE_EQ|INE155A01022",
    "M&M": "NSE_EQ|INE101A01026",
    "SUNPHARMA": "NSE_EQ|INE044A01036",
    "MARUTI": "NSE_EQ|INE585B01010",
}

TIMEFRAME_TO_MINUTES: dict[str, int] = {
    "1m": 1,
    "3m": 3,
    "5m": 5,
    "15m": 15,
    "1h": 60,
    "1d": 1440,
}

# Thread-safe TTL caches for static intraday history & contract metadata
_CACHE_LOCK = threading.Lock()
_HIST_CACHE: dict[tuple[str, str, str, str], tuple[float, pd.DataFrame]] = {}
_CONTRACT_CACHE: dict[str, tuple[float, list[dict[str, Any]]]] = {}
_HIST_TTL_SECS = 900.0       # 15 minutes for past-day historical candles
_CONTRACT_TTL_SECS = 1800.0  # 30 minutes for option contract metadata


def resolve_upstox_instrument_key(index_name: str) -> str:
    """Map an index alias (e.g. NIFTY50) or raw Upstox instrument_key to its v2 key."""
    if "|" in index_name:
        return index_name.strip()
    spec = resolve_index_spec(index_name)
    if spec.key in UPSTOX_INSTRUMENT_KEYS:
        return UPSTOX_INSTRUMENT_KEYS[spec.key]
    supported = ", ".join(k for k in UPSTOX_INSTRUMENT_KEYS if k != "INDIAVIX")
    raise ValueError(
        f"Asset '{index_name}' does not have a built-in Upstox key. "
        f"Supported aliases: {supported} (or pass an Upstox key like 'NSE_INDEX|Nifty 50')."
    )


def parse_upstox_candles(candles: list[list[Any]]) -> pd.DataFrame:
    """Convert Upstox v2 candle array [[ts, o, h, l, c, v, oi], ...] into chronological OHLCV DataFrame."""
    if not candles:
        raise ValueError("Upstox returned no candle data (market may be closed or token invalid).")

    rows = []
    timestamps = []
    for row in candles:
        if len(row) < 6:
            continue
        timestamps.append(str(row[0]))
        rows.append(
            {
                "Open": float(row[1]),
                "High": float(row[2]),
                "Low": float(row[3]),
                "Close": float(row[4]),
                "Volume": float(row[5]) if row[5] is not None else 0.0,
            }
        )

    df = pd.DataFrame(rows, index=timestamps)
    # Upstox returns newest candle first; sort chronologically ascending
    df = df.iloc[::-1].copy()
    return df


def summarize_upstox_option_chain(
    chain_items: list[dict[str, Any]],
    expiry_date: Optional[str] = None,
    contract_meta: Optional[dict[str, dict[str, Any]]] = None,
    next_expiry_date: Optional[str] = None,
    is_expiry_today: bool = False,
) -> DerivativesData:
    """Compute PCR, Call/Put OI walls, and per-strike tradable keys, LTP, and delta from Upstox option chain."""
    total_call_oi = 0.0
    total_put_oi = 0.0
    max_call_oi = -1.0
    max_put_oi = -1.0
    call_wall: Optional[float] = None
    put_wall: Optional[float] = None
    option_quotes: dict[str, OptionQuote] = {}
    meta_map = contract_meta or {}

    for item in chain_items:
        strike = item.get("strike_price")
        if strike is None:
            continue
        strike_val = float(strike)
        strike_int = int(round(strike_val))

        ce = item.get("call_options") or {}
        pe = item.get("put_options") or {}
        ce_md = ce.get("market_data") or {}
        pe_md = pe.get("market_data") or {}
        ce_greeks = ce.get("option_greeks") or {}
        pe_greeks = pe.get("option_greeks") or {}

        ce_oi = float(ce_md.get("oi") or 0.0)
        pe_oi = float(pe_md.get("oi") or 0.0)
        ce_ltp = float(ce_md.get("ltp") or 0.0)
        pe_ltp = float(pe_md.get("ltp") or 0.0)

        ce_key = ce.get("instrument_key")
        pe_key = pe.get("instrument_key")
        ce_meta = meta_map.get(ce_key or "", {})
        pe_meta = meta_map.get(pe_key or "", {})

        if ce_ltp > 0:
            option_quotes[f"{strike_int}_CE"] = OptionQuote(
                strike=strike_val,
                option_type="CE",
                ltp=round(ce_ltp, 2),
                instrument_key=ce_key,
                trading_symbol=ce_meta.get("trading_symbol"),
                lot_size=int(ce_meta["lot_size"]) if ce_meta.get("lot_size") else None,
                delta=float(ce_greeks["delta"]) if ce_greeks.get("delta") is not None else None,
                iv=float(ce_greeks["iv"]) if ce_greeks.get("iv") is not None else None,
                oi=ce_oi,
            )
        if pe_ltp > 0:
            option_quotes[f"{strike_int}_PE"] = OptionQuote(
                strike=strike_val,
                option_type="PE",
                ltp=round(pe_ltp, 2),
                instrument_key=pe_key,
                trading_symbol=pe_meta.get("trading_symbol"),
                lot_size=int(pe_meta["lot_size"]) if pe_meta.get("lot_size") else None,
                delta=float(pe_greeks["delta"]) if pe_greeks.get("delta") is not None else None,
                iv=float(pe_greeks["iv"]) if pe_greeks.get("iv") is not None else None,
                oi=pe_oi,
            )

        total_call_oi += ce_oi
        total_put_oi += pe_oi
        if ce_oi > max_call_oi and ce_oi > 0:
            max_call_oi = ce_oi
            call_wall = strike_val
        if pe_oi > max_put_oi and pe_oi > 0:
            max_put_oi = pe_oi
            put_wall = strike_val

    pcr = round(total_put_oi / total_call_oi, 2) if total_call_oi > 0 else None
    return DerivativesData(
        pcr=pcr,
        call_oi_wall=call_wall,
        put_oi_wall=put_wall,
        expiry_date=expiry_date,
        next_expiry_date=next_expiry_date,
        is_expiry_today=is_expiry_today,
        option_quotes=option_quotes,
        notes=f"Auto-fetched from Upstox live option chain (expiry: {expiry_date})" if expiry_date else "Auto-fetched from Upstox live option chain",
    )


def aggregate_nse_candles(df: pd.DataFrame, tf_mins: int) -> pd.DataFrame:
    """Aggregate 1m/30m OHLCV bars into exact NSE clock-aligned candles (09:15, 09:20, ...) without crossing days."""
    from datetime import datetime, timedelta

    if tf_mins <= 1 or df.empty:
        return df.copy()

    buckets: dict[str, dict[str, float]] = {}
    for ts_raw, row in df.iterrows():
        ts_str = str(ts_raw)
        try:
            dt = datetime.fromisoformat(ts_str)
            mins_since_open = (dt.hour * 60 + dt.minute) - (9 * 60 + 15)
            if mins_since_open < 0:
                bucket_idx = 0
            else:
                bucket_idx = mins_since_open // tf_mins
            bucket_open = dt.replace(hour=9, minute=15, second=0, microsecond=0) + timedelta(
                minutes=bucket_idx * tf_mins
            )
            key = bucket_open.isoformat()
        except Exception:
            key = ts_str

        o, h, l, c, v = (
            float(row["Open"]),
            float(row["High"]),
            float(row["Low"]),
            float(row["Close"]),
            float(row["Volume"]),
        )
        if key not in buckets:
            buckets[key] = {"Open": o, "High": h, "Low": l, "Close": c, "Volume": v}
        else:
            b = buckets[key]
            if h > b["High"]:
                b["High"] = h
            if l < b["Low"]:
                b["Low"] = l
            b["Close"] = c
            b["Volume"] += v

    keys = sorted(buckets.keys())
    return pd.DataFrame([buckets[k] for k in keys], index=keys)


def _append_live_daily_bar(daily_df: pd.DataFrame, base_1m: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Synthesize today's live daily candle from today's 1m bars and append if not already in daily_df."""
    if base_1m is None or base_1m.empty:
        return daily_df
    latest_day = str(base_1m.index[-1])[:10]
    today_1m = base_1m[[str(idx).startswith(latest_day) for idx in base_1m.index]]
    if today_1m.empty:
        return daily_df
    live_row = pd.DataFrame(
        [
            {
                "Open": float(today_1m["Open"].iloc[0]),
                "High": float(today_1m["High"].max()),
                "Low": float(today_1m["Low"].min()),
                "Close": float(today_1m["Close"].iloc[-1]),
                "Volume": float(today_1m["Volume"].sum()),
            }
        ],
        index=[f"{latest_day}T00:00:00+05:30"],
    )
    if not daily_df.empty and str(daily_df.index[-1]).startswith(latest_day):
        merged = pd.concat([daily_df.iloc[:-1], live_row])
    else:
        merged = pd.concat([daily_df, live_row])
    return merged


class UpstoxClient:
    """Minimal, dependency-free Upstox REST API v2 client using httpx."""

    def __init__(self, access_token: str) -> None:
        token = access_token.strip()
        if not token:
            raise ValueError("Upstox access token is required.")
        self.access_token = token
        self.headers = {
            "Accept": "application/json",
            "Authorization": f"Bearer {self.access_token}",
        }
        self._http = httpx.Client(timeout=20.0, headers=self.headers)

    def close(self) -> None:
        self._http.close()

    def _get(self, path: str, params: Optional[dict[str, Any]] = None) -> Any:
        url = f"{UPSTOX_API_BASE}{path}"
        last_exc: Optional[Exception] = None
        for attempt in range(3):
            try:
                resp = self._http.get(url, params=params)
            except (httpx.TimeoutException, httpx.ConnectError, httpx.ReadError) as exc:
                last_exc = exc
                if attempt < 2:
                    time.sleep(0.4 * (2 ** attempt))
                    continue
                raise RuntimeError(f"Upstox network error after retries: {exc}") from exc

            if resp.status_code == 401:
                raise PermissionError("Upstox access token is invalid or expired (401 Unauthorized).")
            if resp.status_code in (429, 502, 503, 504) and attempt < 2:
                time.sleep(0.5 * (2 ** attempt))
                continue
            resp.raise_for_status()
            data = resp.json()
            if data.get("status") != "success":
                errors = data.get("errors") or data.get("message") or "Unknown Upstox API error"
                raise RuntimeError(f"Upstox API error: {errors}")
            return data.get("data") or {}
        raise RuntimeError(f"Upstox request failed: {last_exc}")

    def verify_connection(self) -> dict[str, Any]:
        """Verify access token via /user/profile, with fallback for read-only/extended Analytics tokens."""
        try:
            profile = self._get("/user/profile")
            return {
                "connected": True,
                "user_name": profile.get("user_name") or profile.get("user_id") or "Upstox User",
                "email": profile.get("email"),
                "exchanges": profile.get("exchanges", []),
            }
        except PermissionError:
            today = date.today()
            df = self.fetch_historical_candles(
                UPSTOX_INSTRUMENT_KEYS["NIFTY50"],
                interval="day",
                from_date=today - timedelta(days=7),
                to_date=today,
            )
            if df.empty:
                raise PermissionError("Upstox access token is invalid or expired.")
            return {
                "connected": True,
                "user_name": "Upstox Market-Data Token",
                "email": None,
                "exchanges": ["NSE_INDEX"],
            }

    def fetch_intraday_candles(self, instrument_key: str, interval: str = "1minute") -> pd.DataFrame:
        encoded = quote(instrument_key, safe="")
        data = self._get(f"/historical-candle/intraday/{encoded}/{interval}")
        return parse_upstox_candles(data.get("candles") or [])

    def fetch_historical_candles(
        self,
        instrument_key: str,
        interval: str,
        from_date: date,
        to_date: date,
    ) -> pd.DataFrame:
        cache_key = (instrument_key, interval, from_date.isoformat(), to_date.isoformat())
        now = time.monotonic()
        with _CACHE_LOCK:
            hit = _HIST_CACHE.get(cache_key)
            if hit and (now - hit[0]) < _HIST_TTL_SECS:
                return hit[1].copy()

        encoded = quote(instrument_key, safe="")
        data = self._get(
            f"/historical-candle/{encoded}/{interval}/{to_date.isoformat()}/{from_date.isoformat()}"
        )
        df = parse_upstox_candles(data.get("candles") or [])
        with _CACHE_LOCK:
            _HIST_CACHE[cache_key] = (now, df.copy())
        return df

    def fetch_india_vix(self) -> Optional[float]:
        # Prefer today's live intraday India VIX, falling back to latest daily close
        try:
            live_vix = self.fetch_intraday_candles(UPSTOX_INSTRUMENT_KEYS["INDIAVIX"], interval="1minute")
            if not live_vix.empty:
                return round(float(live_vix["Close"].iloc[-1]), 2)
        except Exception:
            pass
        try:
            today = date.today()
            df = self.fetch_historical_candles(
                UPSTOX_INSTRUMENT_KEYS["INDIAVIX"],
                interval="day",
                from_date=today - timedelta(days=10),
                to_date=today,
            )
            if not df.empty:
                return round(float(df["Close"].iloc[-1]), 2)
        except Exception:
            return None
        return None

    def fetch_option_chain_metrics(self, instrument_key: str) -> Optional[DerivativesData]:
        """Fetch nearest expiry option chain and compute PCR + Call/Put OI walls + expiry-day flag."""
        try:
            now = time.monotonic()
            contracts: Any = None
            with _CACHE_LOCK:
                hit = _CONTRACT_CACHE.get(instrument_key)
                if hit and (now - hit[0]) < _CONTRACT_TTL_SECS:
                    contracts = hit[1]
            if contracts is None:
                contracts = self._get("/option/contract", params={"instrument_key": instrument_key})
                if isinstance(contracts, list) and contracts:
                    with _CACHE_LOCK:
                        _CONTRACT_CACHE[instrument_key] = (now, contracts)
            if not isinstance(contracts, list) or not contracts:
                return None
            expiries = sorted({str(c.get("expiry")) for c in contracts if c.get("expiry")})
            if not expiries:
                return None
            nearest_expiry = expiries[0]
            next_expiry = expiries[1] if len(expiries) > 1 else None
            is_expiry_today = nearest_expiry == date.today().isoformat()
            # On expiry day, automatically select next weekly expiry to avoid rapid theta decay
            active_expiry = next_expiry if (is_expiry_today and next_expiry) else nearest_expiry
            contract_meta = {
                str(c["instrument_key"]): {
                    "trading_symbol": c.get("trading_symbol"),
                    "lot_size": c.get("lot_size"),
                }
                for c in contracts
                if c.get("instrument_key") and str(c.get("expiry")) == active_expiry
            }
            chain = self._get(
                "/option/chain",
                params={"instrument_key": instrument_key, "expiry_date": active_expiry},
            )
            if isinstance(chain, list) and chain:
                return summarize_upstox_option_chain(
                    chain,
                    expiry_date=active_expiry,
                    contract_meta=contract_meta,
                    next_expiry_date=next_expiry,
                    is_expiry_today=is_expiry_today,
                )
        except Exception:
            return None
        return None

    def fetch_multi_timeframe_bundles(
        self,
        index_name: str,
        timeframes: list[str],
        include_option_chain: bool = True,
        vix_val: Optional[float] = None,
    ) -> tuple[dict[str, MarketBundle], Optional[DerivativesData]]:
        """Fetch raw candles once per index and build exact NSE clock-aligned bundles (with live today bar on all TFs)."""
        spec = resolve_index_spec(index_name)
        instrument_key = resolve_upstox_instrument_key(index_name)
        today = date.today()
        needs_daily_swing = any(tf.lower() == "1d" for tf in timeframes)
        needs_intraday = any(tf.lower() != "1d" for tf in timeframes)

        frames: list[pd.DataFrame] = []
        if needs_intraday:
            try:
                hist_1m = self.fetch_historical_candles(
                    instrument_key,
                    interval="1minute",
                    from_date=today - timedelta(days=14),
                    to_date=today,
                )
                if not hist_1m.empty:
                    frames.append(hist_1m)
            except Exception:
                pass

        # Always fetch today's live 1-minute candles so 1h and 1d include live price action
        live_1m: Optional[pd.DataFrame] = None
        try:
            live_1m = self.fetch_intraday_candles(instrument_key, interval="1minute")
            if not live_1m.empty:
                frames.append(live_1m)
        except Exception:
            pass

        base_1m: Optional[pd.DataFrame] = None
        if frames:
            base_1m = pd.concat(frames)
            base_1m = base_1m[~base_1m.index.duplicated(keep="last")].sort_index()

        # Fetch 180-day daily candles for swing (50 EMA) or 30-day for intraday PDH/PDL/CPR
        daily_lookback = 180 if needs_daily_swing else 30
        hist_daily_df = self.fetch_historical_candles(
            instrument_key,
            interval="day",
            from_date=today - timedelta(days=daily_lookback),
            to_date=today,
        )
        daily_df = _append_live_daily_bar(hist_daily_df, live_1m if live_1m is not None else base_1m)
        if len(daily_df) < 2 and base_1m is not None:
            daily_df = base_1m.copy()

        if needs_intraday and base_1m is None:
            raise RuntimeError(
                f"Could not fetch live or recent 1-minute candles from Upstox for {instrument_key}."
            )

        # Build live 1h candles by combining 45-day 30m history + today's live 1m candles (no same-day overlap)
        hourly_df: Optional[pd.DataFrame] = None
        if any(tf.lower() in ("15m", "1h") for tf in timeframes):
            h_frames: list[pd.DataFrame] = []
            live_day = str(live_1m.index[-1])[:10] if (live_1m is not None and not live_1m.empty) else None
            try:
                hist_30m = self.fetch_historical_candles(
                    instrument_key,
                    interval="30minute",
                    from_date=today - timedelta(days=45),
                    to_date=today,
                )
                if not hist_30m.empty:
                    if live_day:
                        hist_30m = hist_30m[[not str(idx).startswith(live_day) for idx in hist_30m.index]]
                    if not hist_30m.empty:
                        h_frames.append(hist_30m)
            except Exception:
                pass
            if live_1m is not None and not live_1m.empty:
                h_frames.append(live_1m)
            if h_frames:
                combined_h = pd.concat(h_frames).sort_index()
                hourly_df = aggregate_nse_candles(combined_h, tf_mins=60)

        resolved_vix = vix_val if vix_val is not None else self.fetch_india_vix()
        derivatives = (
            self.fetch_option_chain_metrics(instrument_key) if include_option_chain else None
        )

        bundles: dict[str, MarketBundle] = {}
        for tf in timeframes:
            tf_key = tf.lower()
            tf_mins = TIMEFRAME_TO_MINUTES.get(tf_key, 5)
            if tf_key == "1d":
                intraday_df = daily_df.copy()
                htf_df = _aggregate_bars(daily_df, group_size=5) if len(daily_df) >= 25 else daily_df.copy()
            elif tf_key == "1h" and hourly_df is not None and len(hourly_df) >= 25:
                intraday_df = hourly_df.copy()
                htf_df = daily_df if len(daily_df) >= 20 else intraday_df.copy()
            else:
                assert base_1m is not None
                intraday_df = base_1m if tf_mins == 1 else aggregate_nse_candles(base_1m, tf_mins=tf_mins)
                if tf_mins <= 5:
                    htf_df = aggregate_nse_candles(base_1m, tf_mins=15)
                elif hourly_df is not None and len(hourly_df) >= 25:
                    htf_df = hourly_df.copy()
                else:
                    htf_df = aggregate_nse_candles(base_1m, tf_mins=60)
                if len(htf_df) < 25:
                    htf_df = intraday_df.copy()

            bundles[tf] = MarketBundle(
                spec=spec,
                timeframe=tf,
                intraday_df=intraday_df,
                htf_df=htf_df,
                daily_df=daily_df,
                vix=resolved_vix,
            )
        return bundles, derivatives

    def fetch_market_bundle(
        self,
        index_name: str,
        timeframe: str = "5m",
        include_option_chain: bool = True,
    ) -> tuple[MarketBundle, Optional[DerivativesData]]:
        """Fetch live intraday, HTF, daily, VIX, and optional option chain from Upstox v2."""
        bundles, derivatives = self.fetch_multi_timeframe_bundles(
            index_name=index_name,
            timeframes=[timeframe],
            include_option_chain=include_option_chain,
        )
        return bundles[timeframe], derivatives
