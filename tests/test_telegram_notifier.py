"""Tests for the 15-minute multi-timeframe index trading Telegram notifier."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import subprocess
import sys
from unittest.mock import MagicMock

import pytest

from agent.analyzer import IndexQuantAgent
from agent.market_data import generate_demo_bundle
import notify_telegram as nt


def test_is_nse_market_open():
    assert nt.is_nse_market_open(datetime(2027, 1, 4, 10, 0, tzinfo=nt.IST)) is True
    assert nt.is_nse_market_open(datetime(2027, 1, 4, 9, 15, tzinfo=nt.IST)) is True
    assert nt.is_nse_market_open(datetime(2027, 1, 4, 15, 30, tzinfo=nt.IST)) is True
    assert nt.is_nse_market_open(datetime(2027, 1, 4, 9, 14, tzinfo=nt.IST)) is False
    assert nt.is_nse_market_open(datetime(2027, 1, 4, 15, 31, tzinfo=nt.IST)) is False
    assert nt.is_nse_market_open(datetime(2027, 1, 2, 11, 0, tzinfo=nt.IST)) is False


def test_parse_profiles_and_strategy_cooldowns():
    profiles = nt.parse_profiles("scalp:5m, quant:15m, swing:1h, swing:1d, scalp:5m")
    assert profiles == [("scalp", "5m"), ("quant", "15m"), ("swing", "1h"), ("swing", "1d")]

    assert nt.resolve_cooldown_minutes("scalp", "5m") == 30
    assert nt.resolve_cooldown_minutes("quant", "15m") == 45
    assert nt.resolve_cooldown_minutes("swing", "1h") == 120
    assert nt.resolve_cooldown_minutes("swing", "1d") == 240
    assert nt.resolve_cooldown_minutes("swing", "1d", override_minutes=60) == 60

    with pytest.raises(ValueError):
        nt.parse_profiles("scalp")
    with pytest.raises(ValueError):
        nt.parse_profiles("unknown:5m")
    with pytest.raises(ValueError):
        nt.parse_profiles("scalp:2m")


def test_dedup_and_cooldown_logic(tmp_path: Path):
    bundle = generate_demo_bundle("NIFTY50", timeframe="15m", scenario="bullish")
    report = IndexQuantAgent(use_llm=False).evaluate(bundle)
    assert report.signal == "BUY"

    state_file = tmp_path / "state.json"
    state = nt.load_state(state_file)
    t0 = datetime(2027, 1, 4, 4, 30, tzinfo=timezone.utc)

    ok, _ = nt.should_send_report(
        report, "NIFTY50", "15m", "quant", state, now_utc=t0, cooldown_minutes=45, min_confidence="Low"
    )
    assert ok is True

    nt.record_alert(state, "NIFTY50", "15m", "quant", report, now_utc=t0)
    nt.save_state(state_file, state)

    reloaded = nt.load_state(state_file)
    # Different strategy/timeframe for the same index is tracked independently
    ok_scalp, _ = nt.should_send_report(
        report,
        "NIFTY50",
        "5m",
        "scalp",
        reloaded,
        now_utc=t0 + timedelta(minutes=5),
        cooldown_minutes=30,
        min_confidence="Low",
    )
    assert ok_scalp is True

    ok_15, reason_15 = nt.should_send_report(
        report,
        "NIFTY50",
        "15m",
        "quant",
        reloaded,
        now_utc=t0 + timedelta(minutes=15),
        cooldown_minutes=45,
        min_confidence="Low",
    )
    assert ok_15 is False
    assert "cooldown" in reason_15

    ok_46, _ = nt.should_send_report(
        report,
        "NIFTY50",
        "15m",
        "quant",
        reloaded,
        now_utc=t0 + timedelta(minutes=46),
        cooldown_minutes=45,
        min_confidence="Low",
    )
    assert ok_46 is True

    bear_bundle = generate_demo_bundle("NIFTY50", timeframe="15m", scenario="bearish")
    bear_report = IndexQuantAgent(use_llm=False).evaluate(bear_bundle)
    assert bear_report.signal == "SELL"
    ok_flip, reason_flip = nt.should_send_report(
        bear_report,
        "NIFTY50",
        "15m",
        "quant",
        reloaded,
        now_utc=t0 + timedelta(minutes=5),
        cooldown_minutes=45,
        min_confidence="Low",
    )
    assert ok_flip is True
    assert "signal changed" in reason_flip


def test_wait_and_min_confidence_filters():
    chop_bundle = generate_demo_bundle("BANKNIFTY", timeframe="15m", scenario="choppy")
    chop_report = IndexQuantAgent(use_llm=False).evaluate(chop_bundle)
    assert chop_report.signal == "NO TRADE - WAIT"

    ok, _ = nt.should_send_report(chop_report, "BANKNIFTY", "15m", "quant", {"alerts": {}}, send_wait=False)
    assert ok is False

    ok_wait, _ = nt.should_send_report(chop_report, "BANKNIFTY", "15m", "quant", {"alerts": {}}, send_wait=True)
    assert ok_wait is True

    bull_bundle = generate_demo_bundle("NIFTY50", timeframe="15m", scenario="bullish")
    bull_report = IndexQuantAgent(use_llm=False).evaluate(bull_bundle).model_copy(update={"confidence": "Low"})
    ok_low, reason = nt.should_send_report(
        bull_report, "NIFTY50", "15m", "quant", {"alerts": {}}, min_confidence="Medium"
    )
    assert ok_low is False
    assert "confidence" in reason


def test_format_telegram_message_and_send_mock():
    bundle = generate_demo_bundle("NIFTY50", timeframe="5m", scenario="bullish")
    report = IndexQuantAgent(use_llm=False).evaluate(bundle, strategy="scalp")
    msg = nt.format_telegram_message(
        report,
        data_source="Yahoo Finance",
        scanned_at_ist=datetime(2027, 1, 4, 10, 15, tzinfo=nt.IST),
    )
    assert "BUY SIGNAL" in msg
    assert "SCALP" in msg
    assert "Spot Plan" in msg
    assert "Options Plan" in msg
    assert "Invalidation:" in msg

    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {"ok": True, "result": {"message_id": 123}}

    mock_client = MagicMock()
    mock_client.post.return_value = mock_resp

    res = nt.send_telegram_message("123:abc", "-100999", msg, client=mock_client)
    assert res["ok"] is True
    mock_client.post.assert_called_once()
    call_kwargs = mock_client.post.call_args.kwargs
    assert call_kwargs["json"]["chat_id"] == "-100999"
    assert call_kwargs["json"]["parse_mode"] == "HTML"


def test_cli_multi_profile_demo_dry_run(tmp_path: Path):
    state_file = tmp_path / "notifier_state.json"
    proc = subprocess.run(
        [
            sys.executable,
            "notify_telegram.py",
            "--indices",
            "NIFTY50",
            "--demo",
            "bullish",
            "--min-confidence",
            "Low",
            "--ignore-hours",
            "--dry-run",
            "--send-test-summary",
            "--state-file",
            str(state_file),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "scalp:5m" in proc.stdout
    assert "quant:15m" in proc.stdout
    assert "swing:1h" in proc.stdout
    assert "swing:1d" in proc.stdout
    assert "DRY RUN SUMMARY MESSAGE" in proc.stdout
    assert "Scan complete: 4 analyzed" in proc.stdout
