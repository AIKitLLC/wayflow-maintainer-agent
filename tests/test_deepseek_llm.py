# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""Tests for `DeepSeekFlashLlmClient` and OpenRouter/Gemini fallbacks (neutral fixture values)."""

from __future__ import annotations

import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rul_codegraph_mcp.deepseek_llm import (
    DEFAULT_DEEPSEEK_MAX_OUTPUT_TOKENS,
    DeepSeekFlashLlmClient,
    DeepSeekLlmError,
    build_chat_completion_payload,
    resolve_deepseek_llm_config,
)


class TestDeepSeekFlashLlm(unittest.TestCase):
    def test_defaults_and_env_overrides(self) -> None:
        cfg = resolve_deepseek_llm_config({})
        self.assertEqual(cfg.provider, "deepseek")
        self.assertEqual(cfg.base_url, "https://api.deepseek.com/v1")
        self.assertEqual(cfg.default_model, "deepseek-flash")
        self.assertEqual(cfg.model_chain, ("deepseek-flash",))
        self.assertEqual(cfg.api_key_envs, ("DEEPSEEK_API_KEY",))
        self.assertEqual(cfg.max_output_tokens, DEFAULT_DEEPSEEK_MAX_OUTPUT_TOKENS)

        custom = resolve_deepseek_llm_config(
            {
                "DEEPSEEK_BASE_URL": "https://custom.deepseek.invalid/v1/",
                "DEEPSEEK_MODEL": "deepseek-chat",
                "DEEPSEEK_API_KEY": "fixture-ds-credential",
            }
        )
        self.assertEqual(custom.base_url, "https://custom.deepseek.invalid/v1")
        self.assertEqual(custom.default_model, "deepseek-chat")
        self.assertTrue(custom.api_key_configured)
        self.assertEqual(custom.api_key_env_used, "DEEPSEEK_API_KEY")

        payload = build_chat_completion_payload(
            model="deepseek-flash",
            messages=[{"role": "user", "content": "hi"}],
        )
        self.assertEqual(payload["model"], "deepseek-flash")
        self.assertEqual(payload["max_tokens"], DEFAULT_DEEPSEEK_MAX_OUTPUT_TOKENS)

    def test_rejects_non_https_remote_url(self) -> None:
        with self.assertRaises(DeepSeekLlmError):
            resolve_deepseek_llm_config({"DEEPSEEK_BASE_URL": "http://example.invalid/v1"})

    def test_deepseek_model_chain_and_openrouter_gemini_fallbacks(self) -> None:
        seen_models: list[str] = []

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                self.server.seen.append((self.path, body))  # type: ignore[attr-defined]
                if self.path.startswith("/ds/"):
                    model = body["model"]
                    seen_models.append(model)
                    if model == "deepseek-flash":
                        self.send_response(503)
                        self.end_headers()
                        return
                    resp = {"choices": [{"message": {"content": "from-deepseek-backup"}}]}
                elif self.path.startswith("/or/"):
                    resp = {"choices": [{"message": {"content": "from-openrouter"}}]}
                else:
                    resp = {"candidates": [{"content": {"parts": [{"text": "from-gemini"}]}}]}
                data = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

        server = HTTPServer(("127.0.0.1", 0), _Handler)
        server.seen = []  # type: ignore[attr-defined]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            client = DeepSeekFlashLlmClient(
                env={
                    "OSM_DEEPSEEK_BASE_URL": f"http://127.0.0.1:{port}/ds",
                    "OSM_DEEPSEEK_MODELS": "deepseek-flash,deepseek-chat",
                    "DEEPSEEK_API_KEY": "fixture-ds-credential",
                }
            )
            res = client.chat_completion([{"role": "user", "content": "ping"}])
            self.assertEqual(res.provider, "deepseek")
            self.assertEqual(res.model, "deepseek-chat")
            self.assertEqual(res.attempts, 2)
            self.assertEqual(seen_models, ["deepseek-flash", "deepseek-chat"])

            or_client = DeepSeekFlashLlmClient(
                env={
                    "OSM_OPENROUTER_BASE_URL": f"http://127.0.0.1:{port}/or",
                    "OPENROUTER_API_KEY": "fixture-router-credential",
                }
            )
            or_res = or_client.chat_completion([{"role": "user", "content": "ping"}])
            self.assertEqual(or_res.provider, "openrouter")
            self.assertEqual(or_res.content, "from-openrouter")

            gm_client = DeepSeekFlashLlmClient(
                env={
                    "OSM_GEMINI_BASE_URL": f"http://127.0.0.1:{port}/gm",
                    "GEMINI_API_KEY": "fixture-gemini-credential",
                }
            )
            gm_res = gm_client.chat_completion([{"role": "user", "content": "ping"}])
            self.assertEqual(gm_res.provider, "gemini")
            self.assertEqual(gm_res.content, "from-gemini")

            ds_calls = [body for path, body in server.seen if path.startswith("/ds/")]  # type: ignore[attr-defined]
            for call in ds_calls:
                self.assertEqual(call.get("user_id"), "osm-wayflow")
        finally:
            server.shutdown()
            server.server_close()

    def test_usage_telemetry_parsing_and_prompt_cache_builder_dedup(self) -> None:
        from rul_codegraph_mcp.deepseek_llm import PromptCacheBuilder, parse_openai_usage

        ds = parse_openai_usage(
            {
                "prompt_tokens": 2000,
                "completion_tokens": 100,
                "prompt_cache_hit_tokens": 1920,
                "prompt_cache_miss_tokens": 80,
            }
        )
        assert ds is not None
        self.assertEqual(ds.prompt_cache_hit_tokens, 1920)
        self.assertEqual(ds.prompt_cache_miss_tokens, 80)
        self.assertAlmostEqual(ds.cache_hit_rate_pct, 96.0, places=2)

        oai = parse_openai_usage(
            {
                "prompt_tokens": 1000,
                "completion_tokens": 50,
                "prompt_tokens_details": {"cached_tokens": 960},
            }
        )
        assert oai is not None
        self.assertEqual(oai.prompt_cache_hit_tokens, 960)
        self.assertEqual(oai.prompt_cache_miss_tokens, 40)

        builder = PromptCacheBuilder(static_prefix="STATIC HEADER\n" * 50, max_turns=10)
        first = builder.record_read_observation(turn=1, path="a.py", content="x = 1\n")
        self.assertIn("read_file a.py", first)
        p1 = builder.render_turn_prompt(turn=1)
        second = builder.record_read_observation(turn=2, path="a.py", content="x = 1\n")
        self.assertEqual(second, "T2: [cache-ref: a.py unchanged since Turn 1]")
        p2 = builder.render_turn_prompt(turn=2)
        self.assertTrue(p2.startswith(p1.rsplit("CURSOR:", 1)[0]))


if __name__ == "__main__":
    unittest.main()
