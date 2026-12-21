# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""Tests for `MetaMuseLlmClient` and OpenRouter/Gemini fallbacks (neutral fixture values)."""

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

from rul_codegraph_mcp.meta_llm import (
    DEFAULT_META_MAX_OUTPUT_TOKENS,
    MetaLlmError,
    MetaMuseLlmClient,
    build_chat_completion_payload,
    resolve_meta_llm_config,
)


class TestMetaMuseLlm(unittest.TestCase):
    def test_defaults_and_omits_response_format(self) -> None:
        cfg = resolve_meta_llm_config({})
        self.assertEqual(cfg.base_url, "https://api.meta.ai/v1")
        self.assertEqual(cfg.model_chain, ("muse-ember-1.1", "muse-ember-1.0"))
        self.assertEqual(cfg.max_output_tokens, DEFAULT_META_MAX_OUTPUT_TOKENS)
        self.assertTrue(cfg.omit_json_object_response_format)

        payload = build_chat_completion_payload(
            model="muse-ember-1.1",
            messages=[{"role": "user", "content": "hi"}],
        )
        self.assertEqual(payload["max_tokens"], 262_144)
        self.assertNotIn("response_format", payload)

    def test_rejects_non_https_remote_url(self) -> None:
        with self.assertRaises(MetaLlmError):
            resolve_meta_llm_config({"OSM_META_BASE_URL": "http://example.invalid/v1"})

    def test_model_chain_and_openrouter_fallback(self) -> None:
        seen_models: list[str] = []

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                self.server.seen.append((self.path, body))  # type: ignore[attr-defined]
                if self.path.startswith("/meta/"):
                    model = body["model"]
                    seen_models.append(model)
                    if model == "muse-ember-1.1":
                        self.send_response(503)
                        self.end_headers()
                        return
                    resp = {"choices": [{"message": {"content": "from-muse-1.0"}}]}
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
            client = MetaMuseLlmClient(
                env={
                    "OSM_META_BASE_URL": f"http://127.0.0.1:{port}/meta",
                    "META_API_KEY": "fixture-meta-credential",
                }
            )
            res = client.chat_completion([{"role": "user", "content": "ping"}])
            self.assertEqual(res.provider, "meta-model-api")
            self.assertEqual(res.model, "muse-ember-1.0")
            self.assertEqual(res.attempts, 2)
            self.assertEqual(seen_models, ["muse-ember-1.1", "muse-ember-1.0"])
            for _, body in server.seen:  # type: ignore[attr-defined]
                self.assertNotIn("response_format", body)

            or_client = MetaMuseLlmClient(
                env={
                    "OSM_OPENROUTER_BASE_URL": f"http://127.0.0.1:{port}/or",
                    "OPENROUTER_API_KEY": "fixture-router-credential",
                }
            )
            or_res = or_client.chat_completion([{"role": "user", "content": "ping"}])
            self.assertEqual(or_res.provider, "openrouter")
            self.assertEqual(or_res.content, "from-openrouter")

            gm_client = MetaMuseLlmClient(
                env={
                    "OSM_GEMINI_BASE_URL": f"http://127.0.0.1:{port}/gm",
                    "GEMINI_API_KEY": "fixture-gemini-credential",
                }
            )
            gm_res = gm_client.chat_completion([{"role": "user", "content": "ping"}])
            self.assertEqual(gm_res.provider, "gemini")
            self.assertEqual(gm_res.content, "from-gemini")
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
