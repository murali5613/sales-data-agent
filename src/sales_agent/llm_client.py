"""Provider-agnostic LLM client (Gemini, OpenAI, Anthropic, and deterministic offline fallback)."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

import httpx

from sales_agent.config import MODEL_PRICING_PER_1M


@dataclass
class LLMResponse:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    in_price, out_price = MODEL_PRICING_PER_1M.get(model, (0.20, 0.80))
    return (input_tokens * in_price + output_tokens * out_price) / 1_000_000.0


class LLMClient:
    """Routes calls to Gemini, OpenAI, Anthropic, or offline deterministic mode."""

    def __init__(self, provider: str | None = None) -> None:
        self.provider = (provider or os.getenv("LLM_PROVIDER", "auto")).lower()
        if self.provider == "auto":
            if os.getenv("GEMINI_API_KEY"):
                self.provider = "gemini"
            elif os.getenv("OPENAI_API_KEY"):
                self.provider = "openai"
            elif os.getenv("ANTHROPIC_API_KEY"):
                self.provider = "anthropic"
            else:
                self.provider = "offline"

    @property
    def model_name(self) -> str:
        return {
            "gemini": os.getenv("GEMINI_MODEL", "gemini-3.6-flash"),
            "openai": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            "anthropic": os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-latest"),
            "offline": "offline-mock",
        }.get(self.provider, "offline-mock")

    def complete(self, system: str, prompt: str, fallback_text: str = "") -> LLMResponse:
        if self.provider == "offline":
            if not fallback_text:
                raise RuntimeError(
                    "No LLM API key configured (GEMINI_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY). "
                    "Offline mode is only for unit tests with an explicit sql_hint."
                )
            in_tok = max(1, len(system + prompt) // 4)
            out_tok = max(1, len(fallback_text) // 4)
            return LLMResponse(
                text=fallback_text,
                model="offline-mock",
                input_tokens=in_tok,
                output_tokens=out_tok,
                cost_usd=0.0,
            )

        try:
            if self.provider == "gemini":
                return self._call_gemini(system, prompt)
            if self.provider == "openai":
                return self._call_openai(system, prompt)
            if self.provider == "anthropic":
                return self._call_anthropic(system, prompt)
        except Exception as exc:
            raise RuntimeError(f"LLM provider '{self.provider}' request failed: {exc}") from exc

        return LLMResponse(fallback_text, "offline-deterministic", 0, 0, 0.0)

    def _post_with_retry(
        self,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str] | None = None,
        max_attempts: int = 5,
    ) -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                with httpx.Client(timeout=90.0) as client:
                    resp = client.post(url, headers=headers, json=payload)
                    if resp.status_code == 429 and attempt < max_attempts:
                        retry_after = resp.headers.get("Retry-After")
                        wait_s = float(retry_after) if retry_after and retry_after.isdigit() else 20.0 + 15.0 * (attempt - 1)
                        print(f"    [429 rate limit] waiting {wait_s:.0f}s (attempt {attempt}/{max_attempts})...", flush=True)
                        time.sleep(min(wait_s, 90.0))
                        continue
                    if resp.status_code in {500, 502, 503, 504} and attempt < max_attempts:
                        wait_s = min(3.0 * (2 ** (attempt - 1)), 30.0)
                        print(f"    [{resp.status_code}] retrying in {wait_s:.0f}s (attempt {attempt}/{max_attempts})...", flush=True)
                        time.sleep(wait_s)
                        continue
                    resp.raise_for_status()
                    return resp.json()
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt < max_attempts:
                    wait_s = min(3.0 * (2 ** (attempt - 1)), 30.0)
                    print(f"    [timeout] retrying in {wait_s:.0f}s (attempt {attempt}/{max_attempts})...", flush=True)
                    time.sleep(wait_s)
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    def _call_gemini(self, system: str, prompt: str) -> LLMResponse:
        key = os.environ["GEMINI_API_KEY"]
        model = self.model_name
        # Pass key via header (never query param) so secrets never leak in error URLs/logs
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        headers = {"x-goog-api-key": key, "Content-Type": "application/json"}
        payload: dict[str, Any] = {
            "system_instruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.0},
        }
        data = self._post_with_retry(url, payload, headers=headers)
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        usage = data.get("usageMetadata", {})
        in_tok = int(usage.get("promptTokenCount", len(prompt) // 4))
        out_tok = int(usage.get("candidatesTokenCount", len(text) // 4))
        return LLMResponse(text, model, in_tok, out_tok, estimate_cost(model, in_tok, out_tok))

    def _call_openai(self, system: str, prompt: str) -> LLMResponse:
        key = os.environ["OPENAI_API_KEY"]
        model = self.model_name
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        payload = {
            "model": model,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        }
        with httpx.Client(timeout=30.0) as client:
            resp = client.post("https://api.openai.com/v1/chat/completions", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        in_tok = int(usage.get("prompt_tokens", len(prompt) // 4))
        out_tok = int(usage.get("completion_tokens", len(text) // 4))
        return LLMResponse(text, model, in_tok, out_tok, estimate_cost(model, in_tok, out_tok))

    def _call_anthropic(self, system: str, prompt: str) -> LLMResponse:
        key = os.environ["ANTHROPIC_API_KEY"]
        model = self.model_name
        headers = {
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model,
            "max_tokens": 1024,
            "temperature": 0.0,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
        }
        with httpx.Client(timeout=30.0) as client:
            resp = client.post("https://api.anthropic.com/v1/messages", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        text = data["content"][0]["text"]
        usage = data.get("usage", {})
        in_tok = int(usage.get("input_tokens", len(prompt) // 4))
        out_tok = int(usage.get("output_tokens", len(text) // 4))
        return LLMResponse(text, model, in_tok, out_tok, estimate_cost(model, in_tok, out_tok))
