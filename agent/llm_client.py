"""Local-first LLM synthesis client (Ollama by default, with optional Gemini/OpenAI support)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Optional
import httpx

from agent.models import TradeReport


PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
DEFAULT_PROMPT_PATH = PROMPTS_DIR / "system_prompt.md"
STRATEGY_PROMPTS = {
    "quant": PROMPTS_DIR / "system_prompt.md",
    "scalp": PROMPTS_DIR / "scalper_prompt.md",
    "swing": PROMPTS_DIR / "swing_prompt.md",
}
DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "mistral"


class LLMClient:
    """Routes structured snapshots to local Ollama (default) or optional cloud APIs."""

    def __init__(
        self,
        prompt_path: Path = DEFAULT_PROMPT_PATH,
        ollama_url: Optional[str] = None,
        ollama_model: Optional[str] = None,
    ) -> None:
        self.system_prompt = prompt_path.read_text(encoding="utf-8") if prompt_path.exists() else ""

        self.ollama_url = (ollama_url or os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_URL)).rstrip("/")
        self.ollama_model = (ollama_model or os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)).strip()

        self.provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
        self.gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.gemini_model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
        self.openai_api_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.openai_base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.openai_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()

        self.last_error: Optional[str] = None
        self.last_model_used: Optional[str] = None

    def _prompt_for_strategy(self, strategy: str) -> str:
        path = STRATEGY_PROMPTS.get(strategy, DEFAULT_PROMPT_PATH)
        if path.exists():
            return path.read_text(encoding="utf-8")
        return self.system_prompt

    @property
    def is_configured(self) -> bool:
        if self.provider == "ollama":
            return bool(self.ollama_url and self.ollama_model)
        if self.provider == "gemini":
            return bool(self.gemini_api_key)
        if self.provider == "openai":
            return bool(self.openai_api_key)
        return bool(self.ollama_url and self.ollama_model)

    def check_ollama_status(self) -> tuple[bool, list[str]]:
        """Return (is_online, installed_model_names) for the local Ollama server."""
        try:
            with httpx.Client(timeout=2.5) as client:
                resp = client.get(f"{self.ollama_url}/api/tags")
                resp.raise_for_status()
                models = resp.json().get("models") or []
                return True, [m.get("name", "") for m in models if m.get("name")]
        except Exception:
            return False, []

    def list_ollama_models(self) -> list[str]:
        """Return installed model names from the local Ollama server, or [] if unreachable."""
        _, models = self.check_ollama_status()
        return models

    def _build_user_message(self, report: TradeReport) -> str:
        payload = {
            "strategy": report.strategy,
            "quantitative_snapshot": report.snapshot.model_dump(),
            "rule_engine_baseline": {
                "signal": report.signal,
                "confidence": report.confidence,
                "market_regime": report.market_regime,
                "execution": report.execution.model_dump() if report.execution else None,
            },
        }
        return (
            "Analyze the following verified, non-repainting closed-candle market snapshot and deliver "
            "the trade analysis strictly in your required 4-section Markdown format. "
            "Do not invent prices or indicators outside this data.\n\n"
            f"```json\n{json.dumps(payload, indent=2)}\n```"
        )

    def generate_analysis(self, report: TradeReport) -> Optional[str]:
        """Attempt LLM synthesis; return None with clear last_error on failure."""
        self.last_error = None
        self.last_model_used = None
        self.system_prompt = self._prompt_for_strategy(report.strategy)
        user_msg = self._build_user_message(report)
        try:
            if self.provider == "gemini" and self.gemini_api_key:
                self.last_model_used = self.gemini_model
                return self._call_gemini(user_msg)
            if self.provider == "openai" and self.openai_api_key:
                self.last_model_used = self.openai_model
                return self._call_openai_compat(user_msg)
            return self._call_ollama(user_msg)
        except Exception as exc:
            self.last_error = str(exc)
            print(
                f"[stock-agent] Ollama/LLM unavailable ({exc}); using deterministic quant engine.",
                file=sys.stderr,
            )
            return None

    def _call_ollama(self, user_msg: str) -> Optional[str]:
        online, installed = self.check_ollama_status()
        if not online:
            raise ConnectionError("Ollama server is not running. Start it with `ollama serve`.")
        if not installed:
            raise RuntimeError(
                f"Ollama is running, but no local models are installed yet. Run `ollama pull {self.ollama_model}`."
            )

        selected_model = installed[0]
        for name in installed:
            if name == self.ollama_model or name.startswith(f"{self.ollama_model}:"):
                selected_model = name
                break

        url = f"{self.ollama_url}/api/chat"
        body = {
            "model": selected_model,
            "stream": False,
            "options": {"temperature": 0.2},
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_msg},
            ],
        }
        with httpx.Client(timeout=90.0) as client:
            resp = client.post(url, json=body)
            resp.raise_for_status()
            data = resp.json()
        self.last_model_used = selected_model
        return data.get("message", {}).get("content", "").strip() or None

    def _call_gemini(self, user_msg: str) -> Optional[str]:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.gemini_model}:generateContent?key={self.gemini_api_key}"
        )
        body = {
            "system_instruction": {"parts": [{"text": self.system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_msg}]}],
            "generationConfig": {"temperature": 0.2},
        }
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(url, json=body)
            resp.raise_for_status()
            data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            return None
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts).strip() or None

    def _call_openai_compat(self, user_msg: str) -> Optional[str]:
        url = f"{self.openai_base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.openai_api_key}"}
        body = {
            "model": self.openai_model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_msg},
            ],
        }
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(url, headers=headers, json=body)
            resp.raise_for_status()
            data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            return None
        return choices[0].get("message", {}).get("content", "").strip() or None
