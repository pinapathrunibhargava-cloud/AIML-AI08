"""Groq API client wrapper with .env loading and deterministic local fallback."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from dotenv import load_dotenv

try:
    from groq import Groq
except ImportError:  # pragma: no cover
    Groq = None  # type: ignore[assignment]

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class LLMResponse:
    """Standardized response returned by GroqLLMClient."""

    content: str
    mode: str  # "groq" or "local"
    model: str
    latency_ms: float


class GroqLLMClient:
    """Thin wrapper around Groq API with explicit local fallback support."""

    PLACEHOLDER_KEYS = {"", "your_groq_api_key_here", "changeme", "none"}

    def __init__(
        self,
        mode: Optional[str] = None,
        model: Optional[str] = None,
        env_path: Optional[Path] = None,
    ) -> None:
        load_dotenv(dotenv_path=env_path or (PROJECT_ROOT / ".env"), override=False)
        self.api_key = os.getenv("GROQ_API_KEY", "").strip()
        self.model = model or os.getenv("GROQ_MODEL", "llama-3.1-8b-instant").strip()
        requested_mode = (mode or os.getenv("EVAL_MODE", "auto")).strip().lower()

        if requested_mode not in {"auto", "local", "groq"}:
            raise ValueError(f"Unsupported mode '{requested_mode}'. Use auto, local, or groq.")

        self.requested_mode = requested_mode
        self._client = Groq(api_key=self.api_key) if (Groq and self.has_valid_key) else None

    @property
    def has_valid_key(self) -> bool:
        return bool(self.api_key) and self.api_key.lower() not in self.PLACEHOLDER_KEYS

    @property
    def active_mode(self) -> str:
        if self.requested_mode == "local":
            return "local"
        if self.requested_mode == "groq":
            if not self.has_valid_key or self._client is None:
                raise RuntimeError(
                    "GROQ_API_KEY is missing or invalid in .env while mode='groq' was requested."
                )
            return "groq"
        return "groq" if (self.has_valid_key and self._client is not None) else "local"

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        local_fallback: Callable[[], str],
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> LLMResponse:
        """Execute chat completion via Groq when enabled, otherwise run local_fallback."""
        start = time.perf_counter()
        mode = self.active_mode
        if mode == "groq" and self._client is not None:
            completion = self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            content = (completion.choices[0].message.content or "").strip()
            elapsed = (time.perf_counter() - start) * 1000.0
            return LLMResponse(content=content, mode="groq", model=self.model, latency_ms=elapsed)

        content = local_fallback()
        elapsed = (time.perf_counter() - start) * 1000.0
        return LLMResponse(
            content=content,
            mode="local",
            model=f"local-deterministic({self.model})",
            latency_ms=elapsed,
        )

