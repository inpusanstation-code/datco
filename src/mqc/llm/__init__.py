"""LLM provider 선택.

환경 변수로 고른다 (코드 수정 없이 교체):
  MQC_LLM_PROVIDER = claude(기본) | local | fake
  MQC_LLM_MODEL    = 모델 이름 (claude 기본값: claude-opus-5-5)
  MQC_LOCAL_URL    = 로컬 서버 주소 (기본 http://localhost:8080/v1)
"""

from __future__ import annotations

import os

from .base import LLMError, LLMProvider, LLMRequest, LLMResponse, Message, Usage
from .claude import DEFAULT_CLAUDE_MODEL, ClaudeProvider
from .fake import FakeProvider
from .openai_compat import DEFAULT_LOCAL_URL, OpenAICompatProvider

__all__ = [
    "ClaudeProvider",
    "FakeProvider",
    "LLMError",
    "LLMProvider",
    "LLMRequest",
    "LLMResponse",
    "Message",
    "OpenAICompatProvider",
    "Usage",
    "get_provider",
]


def get_provider(name: str | None = None, model: str | None = None) -> LLMProvider:
    name = (name or os.getenv("MQC_LLM_PROVIDER", "claude")).lower()
    model = model or os.getenv("MQC_LLM_MODEL")
    if name == "claude":
        return ClaudeProvider(model=model or DEFAULT_CLAUDE_MODEL)
    if name == "local":
        if not model:
            raise LLMError("local provider 는 MQC_LLM_MODEL 이 필요합니다 (예: qwen3-8b)")
        return OpenAICompatProvider(
            model=model,
            base_url=os.getenv("MQC_LOCAL_URL", DEFAULT_LOCAL_URL),
            api_key=os.getenv("MQC_LOCAL_API_KEY"),
        )
    if name == "fake":
        return FakeProvider()
    raise LLMError(f"알 수 없는 provider: {name!r} (claude | local | fake)")
