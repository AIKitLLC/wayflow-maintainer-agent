# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""Stdlib-only Meta Model API (`muse-ember-1.1` -> `muse-ember-1.0`) client with OpenRouter/Gemini fallback."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Mapping

DEFAULT_META_PROVIDER = "meta-model-api"
DEFAULT_META_BASE_URL = "https://api.meta.ai/v1"
DEFAULT_META_MODEL = "muse-ember-1.1"
DEFAULT_META_MODEL_CHAIN = ("muse-ember-1.1", "muse-ember-1.0")
DEFAULT_META_API_KEY_ENVS = ("META_API_KEY", "MODEL_API_KEY")
DEFAULT_META_MODELS_ENV = "OSM_META_MODELS"
DEFAULT_META_MAX_OUTPUT_TOKENS = 262_144

DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OPENROUTER_MODEL = "meta-llama/llama-3.3-70b-instruct:free"
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


class MetaLlmError(RuntimeError):
    """Raised when LLM configuration is invalid or all configured providers/models fail."""


def _validate_base_url(raw_url: str) -> str:
    url = raw_url.strip().rstrip("/")
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme == "https" and parsed.hostname:
        return url
    if parsed.scheme == "http" and parsed.hostname in _LOOPBACK_HOSTS:
        return url
    raise MetaLlmError(
        f"LLM base_url must use https:// or loopback http:// (got {raw_url!r})"
    )


def _resolve_api_key(env: Mapping[str, str], names: tuple[str, ...]) -> tuple[str | None, str | None]:
    for key_name in names:
        val = env.get(key_name, "").strip()
        if val:
            return val, key_name
    return None, None


def _resolve_model_chain(env: Mapping[str, str]) -> tuple[str, ...]:
    raw = env.get(DEFAULT_META_MODELS_ENV, "").strip() or env.get("OSM_META_MODEL", "").strip()
    if not raw:
        return DEFAULT_META_MODEL_CHAIN
    models = tuple(m.strip() for m in raw.split(",") if m.strip())
    return models if models else DEFAULT_META_MODEL_CHAIN


@dataclass(frozen=True)
class MetaLlmConfig:
    """Resolved Meta Model API (Muse) runtime configuration."""

    provider: str = DEFAULT_META_PROVIDER
    base_url: str = DEFAULT_META_BASE_URL
    default_model: str = DEFAULT_META_MODEL
    model_chain: tuple[str, ...] = DEFAULT_META_MODEL_CHAIN
    api_key_envs: tuple[str, ...] = DEFAULT_META_API_KEY_ENVS
    models_env: str = DEFAULT_META_MODELS_ENV
    max_output_tokens: int = DEFAULT_META_MAX_OUTPUT_TOKENS
    omit_json_object_response_format: bool = True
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
            "omit_json_object_response_format": self.omit_json_object_response_format,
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
class MetaCompletionResult:
    """Completion response from the first succeeding provider/model."""

    model: str
    content: str
    attempts: int
    provider: str = DEFAULT_META_PROVIDER


def resolve_meta_llm_config(env: Mapping[str, str] | None = None) -> MetaLlmConfig:
    """Resolve Meta Model API config (plus fallback availability) without exposing secrets."""
    source = os.environ if env is None else env
    raw_base = source.get("OSM_META_BASE_URL", "").strip() or DEFAULT_META_BASE_URL
    base_url = _validate_base_url(raw_base)
    model_chain = _resolve_model_chain(source)
    api_key, key_env = _resolve_api_key(source, DEFAULT_META_API_KEY_ENVS)
    or_key, _ = _resolve_api_key(source, ("OPENROUTER_API_KEY",))
    gm_key, _ = _resolve_api_key(source, ("GEMINI_API_KEY", "GOOGLE_API_KEY"))
    return MetaLlmConfig(
        provider=DEFAULT_META_PROVIDER,
        base_url=base_url,
        default_model=model_chain[0],
        model_chain=model_chain,
        api_key_envs=DEFAULT_META_API_KEY_ENVS,
        models_env=DEFAULT_META_MODELS_ENV,
        max_output_tokens=DEFAULT_META_MAX_OUTPUT_TOKENS,
        omit_json_object_response_format=True,
        api_key_configured=api_key is not None,
        api_key_env_used=key_env,
        openrouter_configured=or_key is not None,
        gemini_configured=gm_key is not None,
    )


def build_chat_completion_payload(
    *,
    model: str,
    messages: list[dict[str, str]],
    max_output_tokens: int = DEFAULT_META_MAX_OUTPUT_TOKENS,
    temperature: float | None = None,
) -> dict[str, Any]:
    """Build OpenAI-compatible payload (strictly omits `response_format`)."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": int(max_output_tokens),
    }
    if temperature is not None:
        payload["temperature"] = float(temperature)
    return payload


class MetaMuseLlmClient:
    """Zero-dependency Meta Muse client with OpenRouter and Gemini fallback."""

    def __init__(
        self,
        *,
        env: Mapping[str, str] | None = None,
        timeout_sec: float = 60.0,
    ) -> None:
        self._env = dict(os.environ if env is None else env)
        self.config = resolve_meta_llm_config(self._env)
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
    ) -> MetaCompletionResult:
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
            raise MetaLlmError(f"Empty choices returned by model {model!r}")
        msg = choices[0].get("message") or {}
        return MetaCompletionResult(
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
    ) -> MetaCompletionResult:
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
            raise MetaLlmError(f"Empty Gemini response from model {model!r}")
        return MetaCompletionResult(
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
    ) -> MetaCompletionResult:
        """Invoke Meta Muse chain, then optional OpenRouter and Gemini fallbacks."""
        meta_key, _ = _resolve_api_key(self._env, DEFAULT_META_API_KEY_ENVS)
        or_key, _ = _resolve_api_key(self._env, ("OPENROUTER_API_KEY",))
        gm_key, _ = _resolve_api_key(self._env, ("GEMINI_API_KEY", "GOOGLE_API_KEY"))

        if not (meta_key or or_key or gm_key):
            raise MetaLlmError(
                "Missing LLM API key; set META_API_KEY/MODEL_API_KEY, OPENROUTER_API_KEY, or GEMINI_API_KEY."
            )

        errors: list[str] = []
        attempts = 0

        if meta_key:
            for model in self.config.model_chain:
                attempts += 1
                try:
                    return self._post_openai_compat(
                        provider=DEFAULT_META_PROVIDER,
                        base_url=self.config.base_url,
                        api_key=meta_key,
                        model=model,
                        messages=messages,
                        max_tokens=self.config.max_output_tokens,
                        temperature=temperature,
                        attempts=attempts,
                    )
                except urllib.error.HTTPError as exc:
                    errors.append(f"meta:{model}: HTTP {exc.code}")
                except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, MetaLlmError) as exc:
                    errors.append(f"meta:{model}: {type(exc).__name__}: {exc}")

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
                    max_tokens=min(self.config.max_output_tokens, 16_384),
                    temperature=temperature,
                    attempts=attempts,
                )
            except urllib.error.HTTPError as exc:
                errors.append(f"openrouter:{or_model}: HTTP {exc.code}")
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, MetaLlmError) as exc:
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
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, MetaLlmError) as exc:
                errors.append(f"gemini:{gm_model}: {type(exc).__name__}: {exc}")

        raise MetaLlmError("All configured LLM providers/models failed: " + "; ".join(errors))
