"""Unit tests for atomic_memory.openai_backend (zero live network calls)."""
from __future__ import annotations

import http.client
import json
import unittest
from unittest.mock import patch

from atomic_memory.backend import GenerationConfig
from atomic_memory.openai_backend import (
    OpenAIBackendError,
    OpenAICompatibleBackend,
    resolve_endpoint_spec,
    strip_markdown_json_fence,
)


class _DummyHTTPResponse:
    def __init__(self, body: dict):
        self._raw = json.dumps(body).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class OpenAIBackendTests(unittest.TestCase):
    def test_strip_markdown_json_fence(self):
        self.assertEqual(strip_markdown_json_fence('```json\n{"a": "1"}\n```'), '{"a": "1"}')
        self.assertEqual(strip_markdown_json_fence('  {"a": "1"}  '), '{"a": "1"}')

    def test_missing_api_key_raises(self):
        spec = resolve_endpoint_spec("deepseek", api_key_env="ATOMICUPDATE_NONEXISTENT_TEST_KEY")
        with self.assertRaises(OpenAIBackendError):
            OpenAICompatibleBackend(spec)

    def test_dashscope_disables_thinking_by_default(self):
        spec = resolve_endpoint_spec("dashscope")
        self.assertEqual(spec.disable_thinking_extra, {"enable_thinking": False})

    def test_generate_parses_usage_and_cache_hits(self):
        spec = resolve_endpoint_spec("deepseek")
        backend = OpenAICompatibleBackend(spec, api_key="sk-test-dummy")
        fake_resp = {
            "id": "chatcmpl-123",
            "model": "deepseek-chat",
            "system_fingerprint": "fp_xyz",
            "created": 1760000000,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": '{"city": "Chicago"}'},
                }
            ],
            "usage": {
                "prompt_tokens": 200,
                "completion_tokens": 15,
                "total_tokens": 215,
                "prompt_cache_hit_tokens": 120,
                "prompt_cache_miss_tokens": 80,
            },
        }
        captured = {}

        def fake_urlopen(req, timeout=0):
            captured["url"] = req.full_url
            captured["payload"] = json.loads(req.data.decode("utf-8"))
            return _DummyHTTPResponse(fake_resp)

        with patch("atomic_memory.openai_backend.urlopen", side_effect=fake_urlopen):
            out = backend.generate(
                system_prompt="Return JSON.",
                user_prompt="Extract city.",
                config=GenerationConfig(model="deepseek-chat", temperature=0.0, seed=42, max_output_tokens=64),
                response_schema={"type": "object"},
            )

        self.assertEqual(captured["url"], "https://api.deepseek.com/v1/chat/completions")
        self.assertEqual(captured["payload"]["response_format"], {"type": "json_object"})
        self.assertEqual(captured["payload"]["thinking"], {"type": "disabled"})
        self.assertEqual(out.text, '{"city": "Chicago"}')
        self.assertEqual(out.usage["input_tokens"], 200)
        self.assertEqual(out.usage["output_tokens"], 15)
        self.assertEqual(out.usage["prompt_cache_hit_tokens"], 120)
        self.assertEqual(out.metadata["system_fingerprint"], "fp_xyz")
        self.assertFalse(out.metadata["reasoning_content_present"])

    def test_retries_on_incomplete_read(self):
        spec = resolve_endpoint_spec("deepseek")
        backend = OpenAICompatibleBackend(
            spec, api_key="sk-test-dummy", max_retries=2, retry_backoff_seconds=0.0
        )
        fake_resp = {
            "id": "chatcmpl-retry",
            "model": "deepseek-flash",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": '{"city": "Austin"}'},
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }
        attempts = {"n": 0}

        def flaky_urlopen(req, timeout=0):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise http.client.IncompleteRead(b"", 530)
            return _DummyHTTPResponse(fake_resp)

        with patch("atomic_memory.openai_backend.urlopen", side_effect=flaky_urlopen):
            out = backend.generate(
                system_prompt="Return JSON.",
                user_prompt="Extract city.",
                config=GenerationConfig(model="deepseek-flash", temperature=0.0, seed=42, max_output_tokens=64),
                response_schema={"type": "object"},
            )
        self.assertEqual(attempts["n"], 2)
        self.assertEqual(out.text, '{"city": "Austin"}')


if __name__ == "__main__":
    unittest.main()
