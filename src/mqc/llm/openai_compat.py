"""로컬 모델 provider.

llama.cpp server, vLLM, Ollama 는 모두 OpenAI 형식의 `/v1/chat/completions`
주소를 제공한다. 그래서 SDK 없이 HTTP 요청 하나로 셋 다 쓸 수 있다.
"""

from __future__ import annotations

import time

import httpx

from .base import LLMError, LLMRequest, LLMResponse, Usage

DEFAULT_LOCAL_URL = "http://localhost:8080/v1"


class OpenAICompatProvider:
    name = "local"

    def __init__(
        self,
        model: str,
        base_url: str = DEFAULT_LOCAL_URL,
        api_key: str | None = None,
        timeout_s: float = 120.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = client or httpx.Client(timeout=timeout_s)

    def generate(self, request: LLMRequest) -> LLMResponse:
        messages = []
        if request.system:
            messages.append({"role": "system", "content": request.system})
        messages += [{"role": m.role, "content": m.content} for m in request.messages]
        payload = {"model": self.model, "messages": messages, "max_tokens": request.max_tokens}

        start = time.perf_counter()
        try:
            r = self._client.post(
                f"{self.base_url}/chat/completions", json=payload, headers=self._headers
            )
            r.raise_for_status()
            data = r.json()
            choice = data["choices"][0]
            text = choice["message"]["content"] or ""
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as e:
            raise LLMError(f"{self.name} 호출 실패 ({self.base_url}): {e}") from e
        latency = time.perf_counter() - start

        usage = data.get("usage") or {}
        return LLMResponse(
            text=text,
            model=data.get("model", self.model),
            provider=self.name,
            usage=Usage(usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)),
            latency_s=latency,
            stop_reason=choice.get("finish_reason"),
        )
