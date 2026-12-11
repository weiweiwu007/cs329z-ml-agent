"""Minimal OpenRouter chat client: one request, raw record kept, spend guard.

Provider faults (rate limit, server error, timeout) are retried with backoff and are never
counted as a malformed agent reply. Sampling uses provider defaults, as in V3.
"""

from __future__ import annotations

import fcntl
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from rsi_ml.storage import ensure_ca_bundle, now

API_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "openai/gpt-6-luna"
# Upper-bound price card (USD per million tokens), used only when the provider reports no cost.
PRICE_INPUT, PRICE_OUTPUT = 0.20, 1.00


def load_api_key(path: Path) -> str:
    """Read only the API key from an env file. Its value is never logged or returned elsewhere."""
    values = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip().removeprefix("export ")
        if "=" in line and not line.startswith("#"):
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip("'\"")
    key = values.get("RSI_API_KEY") or values.get("OPENROUTER_API_KEY")
    if not key:
        raise ValueError(f"No RSI_API_KEY or OPENROUTER_API_KEY in {path}.")
    return key


class ProviderUnavailable(RuntimeError):
    """The provider keeps failing. The rollout stops at a resumable point."""


class SpendLimit(RuntimeError):
    """The study's API spend guard was reached."""


@dataclass
class Reply:
    text: str
    truncated: bool
    input_tokens: int
    output_tokens: int
    cost_usd: float
    seconds: float
    raw: dict


class OpenRouterLLM:
    def __init__(
        self,
        *,
        api_key: str,
        ledger: Path,
        max_usd: float,
        model: str = MODEL,
        timeout: float = 180,
        retries: int = 6,
        max_output_tokens: int = 8000,
    ):
        if not api_key:
            raise ValueError("Missing API key.")
        self._key = api_key
        self.model = model
        self.ledger = Path(ledger)
        self.max_usd = max_usd
        self.timeout = timeout
        self.retries = retries
        self.max_output_tokens = max_output_tokens
        ensure_ca_bundle()

    def metadata(self) -> dict:
        return {
            "provider": "openrouter",
            "model": self.model,
            "sampling": "provider defaults",
            "response_format": "json_object",
            "max_output_tokens": self.max_output_tokens,
            "max_usd": self.max_usd,
        }

    def spent(self) -> float:
        if not self.ledger.exists():
            return 0.0
        return sum(json.loads(line)["cost_usd"] for line in self.ledger.read_text().splitlines())

    def _record(self, cost: float, label: str) -> None:
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        with self.ledger.open("a") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            stream.write(json.dumps({"time": now(), "label": label, "cost_usd": cost}) + "\n")

    def __call__(self, system: str, messages: list[dict], *, label: str = "") -> Reply:
        if self.spent() >= self.max_usd:
            raise SpendLimit(f"API spend guard reached ({self.max_usd} USD).")
        body = json.dumps(
            {
                "model": self.model,
                "messages": [{"role": "system", "content": system}, *messages],
                "max_tokens": self.max_output_tokens,
                "response_format": {"type": "json_object"},
                "usage": {"include": True},
            }
        ).encode()
        started = time.monotonic()
        last = "no attempt"
        for attempt in range(self.retries + 1):
            request = urllib.request.Request(
                API_URL,
                data=body,
                headers={
                    "Authorization": f"Bearer {self._key}",
                    "Content-Type": "application/json",
                    "User-Agent": "ml-loop-client",
                },
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    data = json.loads(response.read())
                choice = data["choices"][0]
                text = choice["message"].get("content") or ""
                break
            except urllib.error.HTTPError as error:
                detail = error.read().decode(errors="replace")[:300]
                last = f"HTTP {error.code}: {detail}"
                if error.code in (400, 401, 402, 403, 404):
                    raise ProviderUnavailable(f"Provider refused the request ({last}).") from None
            except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError) as error:
                last = f"{type(error).__name__}: {str(error)[:200]}"
            if attempt == self.retries:
                raise ProviderUnavailable(f"Provider still failing after retries ({last}).")
            time.sleep(min(5 * 2**attempt, 120))
        usage = data.get("usage") or {}
        tokens_in = int(usage.get("prompt_tokens") or 0)
        tokens_out = int(usage.get("completion_tokens") or 0)
        cost = usage.get("cost")
        if not isinstance(cost, (int, float)):
            cost = (tokens_in * PRICE_INPUT + tokens_out * PRICE_OUTPUT) / 1_000_000
        self._record(float(cost), label)
        return Reply(
            text=text,
            truncated=choice.get("finish_reason") == "length",
            input_tokens=tokens_in,
            output_tokens=tokens_out,
            cost_usd=float(cost),
            seconds=time.monotonic() - started,
            raw=data,
        )
