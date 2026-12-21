# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""Stdlib-only DeepSeek Flash client (`deepseek-flash`) with OpenRouter/Gemini fallback."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Mapping

DEFAULT_DEEPSEEK_PROVIDER = "deepseek"
DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_DEEPSEEK_MODEL = "deepseek-flash"
DEFAULT_DEEPSEEK_MODEL_CHAIN = ("deepseek-flash",)
DEFAULT_DEEPSEEK_API_KEY_ENVS = ("DEEPSEEK_API_KEY",)
DEFAULT_DEEPSEEK_MODELS_ENV = "OSM_DEEPSEEK_MODELS"
DEFAULT_DEEPSEEK_MAX_OUTPUT_TOKENS = 8_192

DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OPENROUTER_MODEL = "openrouter/auto"
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


class DeepSeekLlmError(RuntimeError):
    """Raised when LLM configuration is invalid or all configured providers/models fail."""


def _validate_base_url(raw_url: str) -> str:
    url = raw_url.strip().rstrip("/")
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme == "https" and parsed.hostname:
        return url
    if parsed.scheme == "http" and parsed.hostname in _LOOPBACK_HOSTS:
        return url
    raise DeepSeekLlmError(
        f"LLM base_url must use https:// or loopback http:// (got {raw_url!r})"
    )


def _resolve_api_key(env: Mapping[str, str], names: tuple[str, ...]) -> tuple[str | None, str | None]:
    for key_name in names:
        val = env.get(key_name, "").strip()
        if val:
            return val, key_name
    return None, None


def _resolve_model_chain(env: Mapping[str, str]) -> tuple[str, ...]:
    raw = (
        env.get("DEEPSEEK_MODEL", "").strip()
        or env.get("OSM_DEEPSEEK_MODEL", "").strip()
        or env.get(DEFAULT_DEEPSEEK_MODELS_ENV, "").strip()
    )
    if not raw:
        return DEFAULT_DEEPSEEK_MODEL_CHAIN
    models = tuple(m.strip() for m in raw.split(",") if m.strip())
    return models if models else DEFAULT_DEEPSEEK_MODEL_CHAIN


@dataclass(frozen=True)
class DeepSeekLlmConfig:
    """Resolved DeepSeek Flash runtime configuration."""

    provider: str = DEFAULT_DEEPSEEK_PROVIDER
    base_url: str = DEFAULT_DEEPSEEK_BASE_URL
    default_model: str = DEFAULT_DEEPSEEK_MODEL
    model_chain: tuple[str, ...] = DEFAULT_DEEPSEEK_MODEL_CHAIN
    api_key_envs: tuple[str, ...] = DEFAULT_DEEPSEEK_API_KEY_ENVS
    models_env: str = DEFAULT_DEEPSEEK_MODELS_ENV
    max_output_tokens: int = DEFAULT_DEEPSEEK_MAX_OUTPUT_TOKENS
    api_key_configured: bool = False
    api_key_env_used: str | None = None
    openrouter_configured: bool = False
    gemini_configured: bool = False

    def to_summary(self) -> dict[str, Any]:
        """Return a non-secret configuration summary safe for logs and JSON receipts."""
        return {
            "provider": self.provider,
            "base_url": self.base_url,
            "default_model": self.default_model,
            "model_chain": list(self.model_chain),
            "api_key_envs": list(self.api_key_envs),
            "models_env": self.models_env,
            "max_output_tokens": self.max_output_tokens,
            "api_key_configured": self.api_key_configured,
            "api_key_env_used": self.api_key_env_used,
            "fallback_providers": [
                name
                for name, enabled in (
                    ("openrouter", self.openrouter_configured),
                    ("gemini", self.gemini_configured),
                )
                if enabled
            ],
        }


@dataclass(frozen=True)
class DeepSeekCompletionResult:
    """Completion response from the first succeeding provider/model."""

    model: str
    content: str
    attempts: int
    provider: str = DEFAULT_DEEPSEEK_PROVIDER


def resolve_deepseek_llm_config(env: Mapping[str, str] | None = None) -> DeepSeekLlmConfig:
    """Resolve DeepSeek Flash config (plus fallback availability) without exposing secrets."""
    source = os.environ if env is None else env
    raw_base = (
        source.get("DEEPSEEK_BASE_URL", "").strip()
        or source.get("OSM_DEEPSEEK_BASE_URL", "").strip()
        or DEFAULT_DEEPSEEK_BASE_URL
    )
    base_url = _validate_base_url(raw_base)
    model_chain = _resolve_model_chain(source)
    api_key, key_env = _resolve_api_key(source, DEFAULT_DEEPSEEK_API_KEY_ENVS)
    or_key, _ = _resolve_api_key(source, ("OPENROUTER_API_KEY",))
    gm_key, _ = _resolve_api_key(source, ("GEMINI_API_KEY", "GOOGLE_API_KEY"))
    return DeepSeekLlmConfig(
        provider=DEFAULT_DEEPSEEK_PROVIDER,
        base_url=base_url,
        default_model=model_chain[0],
        model_chain=model_chain,
        api_key_envs=DEFAULT_DEEPSEEK_API_KEY_ENVS,
        models_env=DEFAULT_DEEPSEEK_MODELS_ENV,
        max_output_tokens=DEFAULT_DEEPSEEK_MAX_OUTPUT_TOKENS,
        api_key_configured=api_key is not None,
        api_key_env_used=key_env,
        openrouter_configured=or_key is not None,
        gemini_configured=gm_key is not None,
    )


def build_chat_completion_payload(
    *,
    model: str,
    messages: list[dict[str, str]],
    max_output_tokens: int = DEFAULT_DEEPSEEK_MAX_OUTPUT_TOKENS,
    temperature: float | None = None,
) -> dict[str, Any]:
    """Build OpenAI-compatible DeepSeek chat completions payload."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": int(max_output_tokens),
    }
    if temperature is not None:
        payload["temperature"] = float(temperature)
    return payload


class DeepSeekFlashLlmClient:
    """Zero-dependency DeepSeek Flash client with OpenRouter and Gemini fallback."""

    def __init__(
        self,
        *,
        env: Mapping[str, str] | None = None,
        timeout_sec: float = 60.0,
    ) -> None:
        self._env = dict(os.environ if env is None else env)
        self.config = resolve_deepseek_llm_config(self._env)
        self.timeout_sec = max(1.0, float(timeout_sec))

    def _post_openai_compat(
        self,
        *,
        provider: str,
        base_url: str,
        api_key: str,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float | None,
        attempts: int,
    ) -> DeepSeekCompletionResult:
        endpoint = f"{_validate_base_url(base_url)}/chat/completions"
        payload = build_chat_completion_payload(
            model=model,
            messages=messages,
            max_output_tokens=max_tokens,
            temperature=temperature,
        )
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            raw = resp.read().decode("utf-8")
        parsed = json.loads(raw)
        choices = parsed.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            raise DeepSeekLlmError(f"Empty choices returned by model {model!r}")
        msg = choices[0].get("message") or {}
        return DeepSeekCompletionResult(
            model=model,
            content=str(msg.get("content", "")),
            attempts=attempts,
            provider=provider,
        )

    def _post_gemini(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        messages: list[dict[str, str]],
        temperature: float | None,
        attempts: int,
    ) -> DeepSeekCompletionResult:
        safe_base = _validate_base_url(base_url)
        endpoint = f"{safe_base}/models/{urllib.parse.quote(model, safe='')}:generateContent"
        contents = [
            {
                "role": "model" if m.get("role") == "assistant" else "user",
                "parts": [{"text": str(m.get("content", ""))}],
            }
            for m in messages
        ]
        payload: dict[str, Any] = {"contents": contents}
        if temperature is not None:
            payload["generationConfig"] = {"temperature": float(temperature)}
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={
                "x-goog-api-key": api_key,
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            raw = resp.read().decode("utf-8")
        parsed = json.loads(raw)
        candidates = parsed.get("candidates") or []
        parts = (((candidates[0] if candidates else {}).get("content") or {}).get("parts") or [])
        text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))
        if not text:
            raise DeepSeekLlmError(f"Empty Gemini response from model {model!r}")
        return DeepSeekCompletionResult(
            model=model,
            content=text,
            attempts=attempts,
            provider="gemini",
        )

    def chat_completion(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
    ) -> DeepSeekCompletionResult:
        """Invoke DeepSeek Flash chain, then optional OpenRouter and Gemini fallbacks."""
        ds_key, _ = _resolve_api_key(self._env, DEFAULT_DEEPSEEK_API_KEY_ENVS)
        or_key, _ = _resolve_api_key(self._env, ("OPENROUTER_API_KEY",))
        gm_key, _ = _resolve_api_key(self._env, ("GEMINI_API_KEY", "GOOGLE_API_KEY"))

        if not (ds_key or or_key or gm_key):
            raise DeepSeekLlmError(
                "Missing LLM API key; set DEEPSEEK_API_KEY, OPENROUTER_API_KEY, or GEMINI_API_KEY."
            )

        errors: list[str] = []
        attempts = 0

        if ds_key:
            for model in self.config.model_chain:
                attempts += 1
                try:
                    return self._post_openai_compat(
                        provider=DEFAULT_DEEPSEEK_PROVIDER,
                        base_url=self.config.base_url,
                        api_key=ds_key,
                        model=model,
                        messages=messages,
                        max_tokens=self.config.max_output_tokens,
                        temperature=temperature,
                        attempts=attempts,
                    )
                except urllib.error.HTTPError as exc:
                    errors.append(f"deepseek:{model}: HTTP {exc.code}")
                except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, DeepSeekLlmError) as exc:
                    errors.append(f"deepseek:{model}: {type(exc).__name__}: {exc}")

        if or_key:
            or_base = self._env.get("OSM_OPENROUTER_BASE_URL", "").strip() or DEFAULT_OPENROUTER_BASE_URL
            or_model = self._env.get("OSM_OPENROUTER_MODEL", "").strip() or DEFAULT_OPENROUTER_MODEL
            attempts += 1
            try:
                return self._post_openai_compat(
                    provider="openrouter",
                    base_url=or_base,
                    api_key=or_key,
                    model=or_model,
                    messages=messages,
                    max_tokens=self.config.max_output_tokens,
                    temperature=temperature,
                    attempts=attempts,
                )
            except urllib.error.HTTPError as exc:
                errors.append(f"openrouter:{or_model}: HTTP {exc.code}")
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, DeepSeekLlmError) as exc:
                errors.append(f"openrouter:{or_model}: {type(exc).__name__}: {exc}")

        if gm_key:
            gm_base = self._env.get("OSM_GEMINI_BASE_URL", "").strip() or DEFAULT_GEMINI_BASE_URL
            gm_model = self._env.get("OSM_GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL
            attempts += 1
            try:
                return self._post_gemini(
                    base_url=gm_base,
                    api_key=gm_key,
                    model=gm_model,
                    messages=messages,
                    temperature=temperature,
                    attempts=attempts,
                )
            except urllib.error.HTTPError as exc:
                errors.append(f"gemini:{gm_model}: HTTP {exc.code}")
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, DeepSeekLlmError) as exc:
                errors.append(f"gemini:{gm_model}: {type(exc).__name__}: {exc}")

        raise DeepSeekLlmError("All configured LLM providers/models failed: " + "; ".join(errors))
