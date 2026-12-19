"""
LLM provider abstraction for the RAG explanation layer.

LOCKED order (spec §48): Gemini (primary) -> Groq (fallback 1) -> Llama
(fallback 2). RAGService must depend only on the LLMProvider interface /
ProviderManager, never on a concrete provider class directly.

If all providers fail, callers get an explicit LLM_UNAVAILABLE result and
must fall back to the deterministic evidence explanation
(backend/rag/deterministic.py) — never pretend a fallback explanation came
from an LLM.
"""
from __future__ import annotations

import abc
import dataclasses
import logging
import time
from typing import List, Optional

logger = logging.getLogger("eduguard.rag.providers")


@dataclasses.dataclass
class ProviderAttempt:
    provider_name: str
    success: bool
    latency_seconds: float
    failure_reason: Optional[str] = None


@dataclasses.dataclass
class GenerationResult:
    text: Optional[str]
    final_provider: Optional[str]  # None if all failed
    attempts: List[ProviderAttempt]
    status: str  # "OK" | "LLM_UNAVAILABLE"


class LLMProvider(abc.ABC):
    name: str = "base"

    @abc.abstractmethod
    def is_configured(self) -> bool:
        """True if this provider has the credentials/endpoint needed to try."""

    @abc.abstractmethod
    def generate(self, prompt: str, timeout_seconds: float) -> str:
        """Raise an exception on any failure; return generated text on success."""


class GeminiProvider(LLMProvider):
    name = "gemini"

    def __init__(self, api_key: Optional[str], model: str):
        self.api_key = api_key
        self.model = model

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def generate(self, prompt: str, timeout_seconds: float) -> str:
        if not self.is_configured():
            raise RuntimeError("Gemini API key not configured")
        import google.generativeai as genai  # imported lazily; optional dependency

        genai.configure(api_key=self.api_key)
        model = genai.GenerativeModel(self.model)
        response = model.generate_content(prompt, request_options={"timeout": timeout_seconds})
        if not getattr(response, "text", None):
            raise RuntimeError("Gemini returned an empty response")
        return response.text


class GroqProvider(LLMProvider):
    name = "groq"

    def __init__(self, api_key: Optional[str], model: str):
        self.api_key = api_key
        self.model = model

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def generate(self, prompt: str, timeout_seconds: float) -> str:
        if not self.is_configured():
            raise RuntimeError("Groq API key not configured")
        from groq import Groq  # imported lazily; optional dependency

        client = Groq(api_key=self.api_key, timeout=timeout_seconds)
        completion = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
        )
        text = completion.choices[0].message.content
        if not text:
            raise RuntimeError("Groq returned an empty response")
        return text


class LlamaProvider(LLMProvider):
    """Local/self-hosted Llama, e.g. via an Ollama-compatible HTTP endpoint."""
    name = "llama"

    def __init__(self, base_url: Optional[str], model: str):
        self.base_url = base_url
        self.model = model

    def is_configured(self) -> bool:
        return bool(self.base_url)

    def generate(self, prompt: str, timeout_seconds: float) -> str:
        if not self.is_configured():
            raise RuntimeError("Llama endpoint (LLAMA_BASE_URL) not configured")
        import requests  # optional dependency

        resp = requests.post(
            f"{self.base_url.rstrip('/')}/api/generate",
            json={"model": self.model, "prompt": prompt, "stream": False},
            timeout=timeout_seconds,
        )
        resp.raise_for_status()
        data = resp.json()
        text = data.get("response")
        if not text:
            raise RuntimeError("Llama endpoint returned an empty response")
        return text


class ProviderManager:
    """Tries providers strictly in the locked order and logs every attempt."""

    def __init__(self, providers: List[LLMProvider], timeout_seconds: float):
        self.providers = providers  # order matters — this IS the locked order
        self.timeout_seconds = timeout_seconds

    def generate(self, prompt: str) -> GenerationResult:
        attempts: List[ProviderAttempt] = []
        for provider in self.providers:
            if not provider.is_configured():
                attempts.append(ProviderAttempt(
                    provider_name=provider.name, success=False,
                    latency_seconds=0.0, failure_reason="not_configured",
                ))
                logger.info("RAG provider %s skipped: not configured", provider.name)
                continue
            start = time.monotonic()
            try:
                text = provider.generate(prompt, self.timeout_seconds)
                latency = time.monotonic() - start
                attempts.append(ProviderAttempt(provider_name=provider.name, success=True, latency_seconds=latency))
                logger.info("RAG provider %s succeeded in %.2fs", provider.name, latency)
                return GenerationResult(text=text, final_provider=provider.name, attempts=attempts, status="OK")
            except Exception as exc:  # noqa: BLE001 — any provider failure triggers fallback
                latency = time.monotonic() - start
                attempts.append(ProviderAttempt(
                    provider_name=provider.name, success=False,
                    latency_seconds=latency, failure_reason=str(exc),
                ))
                logger.warning("RAG provider %s failed after %.2fs: %s", provider.name, latency, exc)
                continue

        return GenerationResult(text=None, final_provider=None, attempts=attempts, status="LLM_UNAVAILABLE")
