"""OpenAI-compatible HTTP backend for DeepSeek, DashScope, SiliconFlow, and local vLLM/Ollama.

Additive module: uses Python standard library only (zero external dependencies),
mirrors atomic_memory.backend.OllamaBackend metadata and determinism conventions,
and never modifies existing frozen modules.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import http.client
import json
import os
import time
from typing import Any, Dict, List, Mapping, Optional
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from atomic_memory.backend import GenerationConfig, LLMResponse

PROVIDER_PRESETS: Dict[str, Dict[str, Any]] = {
    "deepseek": {
        "base_url": "https://api.deepseek.com/v1",
        "api_key_env": "DEEPSEEK_API_KEY",
        "supports_json_object": True,
        "supports_seed": True,
        "disable_thinking_extra": {"thinking": {"type": "disabled"}},
    },
    "dashscope": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_key_env": "DASHSCOPE_API_KEY",
        "supports_json_object": True,
        "supports_seed": True,
        "disable_thinking_extra": {"enable_thinking": False},
    },
    "siliconflow": {
        "base_url": "https://api.siliconflow.cn/v1",
        "api_key_env": "SILICONFLOW_API_KEY",
        "supports_json_object": True,
        "supports_seed": True,
        "disable_thinking_extra": {"enable_thinking": False},
    },
    "bigmodel": {
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "api_key_env": "ZHIPU_API_KEY",
        "supports_json_object": True,
        "supports_seed": False,
        "disable_thinking_extra": {"thinking": {"type": "disabled"}},
    },
    "ollama_v1": {
        "base_url": "http://127.0.0.1:11434/v1",
        "api_key_env": "OLLAMA_API_KEY",
        "supports_json_object": True,
        "supports_seed": True,
        "disable_thinking_extra": {},
    },
    "custom": {
        "base_url": "",
        "api_key_env": "OPENAI_API_KEY",
        "supports_json_object": True,
        "supports_seed": True,
        "disable_thinking_extra": {},
    },
}


class OpenAIBackendError(RuntimeError):
    pass


def strip_markdown_json_fence(text: str) -> str:
    """Strip outer ```json ... ``` fences if a model wraps JSON despite json_object mode."""
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return stripped


@dataclass(frozen=True)
class OpenAIEndpointSpec:
    provider: str
    base_url: str
    api_key_env: str
    disable_thinking_extra: Mapping[str, Any] = field(default_factory=dict)
    supports_json_object: bool = True
    supports_seed: bool = True


def resolve_endpoint_spec(
    provider: str = "deepseek",
    *,
    base_url: Optional[str] = None,
    api_key_env: Optional[str] = None,
    disable_thinking: bool = True,
) -> OpenAIEndpointSpec:
    key = provider.strip().lower()
    if key not in PROVIDER_PRESETS:
        raise ValueError(
            "Unsupported provider {!r}. Choose from {}".format(
                provider, sorted(PROVIDER_PRESETS.keys())
            )
        )
    preset = PROVIDER_PRESETS[key]
    resolved_url = (base_url or preset["base_url"]).rstrip("/")
    if not resolved_url:
        raise ValueError("base_url must be provided for provider {!r}".format(provider))
    resolved_env = api_key_env or str(preset["api_key_env"])
    extra = dict(preset["disable_thinking_extra"]) if disable_thinking else {}
    return OpenAIEndpointSpec(
        provider=key,
        base_url=resolved_url,
        api_key_env=resolved_env,
        disable_thinking_extra=extra,
        supports_json_object=bool(preset["supports_json_object"]),
        supports_seed=bool(preset["supports_seed"]),
    )


class OpenAICompatibleBackend:
    """Zero-dependency OpenAI-compatible chat completions client with retry & cache stats."""

    def __init__(
        self,
        spec: OpenAIEndpointSpec,
        *,
        api_key: Optional[str] = None,
        timeout_seconds: float = 120.0,
        max_retries: int = 5,
        retry_backoff_seconds: float = 2.0,
    ) -> None:
        self.spec = spec
        env_key = os.environ.get(spec.api_key_env, "").strip()
        resolved_key = (api_key or env_key).strip()
        if not resolved_key and spec.provider != "ollama_v1":
            raise OpenAIBackendError(
                "Missing API key. Set environment variable {} (or pass api_key).".format(
                    spec.api_key_env
                )
            )
        self._api_key = resolved_key or "ollama"
        self.timeout_seconds = float(timeout_seconds)
        self.max_retries = int(max_retries)
        self.retry_backoff_seconds = float(retry_backoff_seconds)

    def _headers(self) -> Dict[str, str]:
        return {
            "Content-Type": "application/json",
            "Authorization": "Bearer " + self._api_key,
            "Accept": "application/json",
        }

    def _request_json(
        self,
        path: str,
        payload: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        url = self.spec.base_url + path
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        method = "GET" if payload is None else "POST"
        last_error: Optional[Exception] = None

        for attempt in range(self.max_retries + 1):
            request = Request(url, data=data, headers=self._headers(), method=method)
            try:
                with urlopen(request, timeout=self.timeout_seconds) as response:
                    raw = response.read().decode("utf-8")
                parsed = json.loads(raw)
                if not isinstance(parsed, dict):
                    raise OpenAIBackendError("API response must be a JSON object.")
                if parsed.get("error"):
                    raise OpenAIBackendError("API error: {!r}".format(parsed["error"]))
                return parsed
            except HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                retryable = exc.code in (408, 429, 500, 502, 503, 504)
                last_error = OpenAIBackendError(
                    "HTTP {} for {}: {}".format(exc.code, url, body[:500])
                )
                if retryable and attempt < self.max_retries:
                    time.sleep(self.retry_backoff_seconds * (2 ** attempt))
                    continue
                raise last_error
            except (TimeoutError, URLError, OSError, http.client.HTTPException, json.JSONDecodeError) as exc:
                last_error = OpenAIBackendError(
                    "Transport/JSON error for {}: {}".format(url, exc)
                )
                if attempt < self.max_retries:
                    time.sleep(self.retry_backoff_seconds * (2 ** attempt))
                    continue
                raise last_error

        assert last_error is not None
        raise last_error

    def list_models(self) -> List[str]:
        data = self._request_json("/models")
        items = data.get("data", [])
        if not isinstance(items, list):
            return []
        return sorted(
            str(item["id"])
            for item in items
            if isinstance(item, dict) and item.get("id")
        )

    def describe(self, model: str) -> Dict[str, Any]:
        available: List[str] = []
        try:
            available = self.list_models()
        except OpenAIBackendError:
            available = []
        return {
            "provider": self.spec.provider,
            "base_url": self.spec.base_url,
            "model": str(model),
            "model_digest": "api:{}:{}".format(self.spec.provider, model),
            "listed_in_models_endpoint": str(model) in available if available else None,
        }

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        config: GenerationConfig,
        response_schema: Optional[Mapping[str, Any]] = None,
        request_id: Optional[str] = None,
    ) -> LLMResponse:
        del request_id  # recorded by caller
        payload: Dict[str, Any] = {
            "model": config.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": float(config.temperature),
            "stream": False,
        }
        if config.max_output_tokens is not None:
            payload["max_tokens"] = int(config.max_output_tokens)
        if config.seed is not None and self.spec.supports_seed:
            payload["seed"] = int(config.seed)
        if response_schema is not None and self.spec.supports_json_object:
            payload["response_format"] = {"type": "json_object"}
        if self.spec.disable_thinking_extra:
            payload.update(self.spec.disable_thinking_extra)

        started = time.perf_counter()
        raw = self._request_json("/chat/completions", payload)
        elapsed = time.perf_counter() - started

        choices = raw.get("choices")
        if not isinstance(choices, list) or not choices:
            raise OpenAIBackendError("API returned empty choices: {!r}".format(raw))
        message = choices[0].get("message", {})
        content = message.get("content")
        reasoning_content = message.get("reasoning_content")
        if content is None:
            content = ""
        if not isinstance(content, str):
            raise OpenAIBackendError("API choice message content is not a string.")

        raw_usage = raw.get("usage") if isinstance(raw.get("usage"), dict) else {}
        usage: Dict[str, int] = {}
        for dst, src in (
            ("input_tokens", "prompt_tokens"),
            ("output_tokens", "completion_tokens"),
            ("total_tokens", "total_tokens"),
            ("prompt_cache_hit_tokens", "prompt_cache_hit_tokens"),
            ("prompt_cache_miss_tokens", "prompt_cache_miss_tokens"),
        ):
            val = raw_usage.get(src)
            if isinstance(val, int):
                usage[dst] = val
        # Nested prompt_tokens_details.cached_tokens (OpenAI / DashScope format)
        details = raw_usage.get("prompt_tokens_details")
        if isinstance(details, dict) and isinstance(details.get("cached_tokens"), int):
            usage.setdefault("prompt_cache_hit_tokens", int(details["cached_tokens"]))
        comp_details = raw_usage.get("completion_tokens_details")
        if isinstance(comp_details, dict) and isinstance(comp_details.get("reasoning_tokens"), int):
            usage["reasoning_tokens"] = int(comp_details["reasoning_tokens"])

        metadata: Dict[str, Any] = {
            "provider": self.spec.provider,
            "base_url": self.spec.base_url,
            "model": str(raw.get("model", config.model)),
            "requested_model": str(config.model),
            "system_fingerprint": raw.get("system_fingerprint"),
            "finish_reason": choices[0].get("finish_reason"),
            "reasoning_content_present": bool(reasoning_content),
            "reasoning_content_chars": len(reasoning_content) if isinstance(reasoning_content, str) else 0,
            "thinking_disabled_param_sent": dict(self.spec.disable_thinking_extra),
            "created": raw.get("created"),
            "latency_seconds": round(elapsed, 4),
        }

        return LLMResponse(
            text=content,
            model=str(raw.get("model", config.model)),
            usage=usage,
            response_id=str(raw.get("id")) if raw.get("id") is not None else None,
            metadata=metadata,
        )
