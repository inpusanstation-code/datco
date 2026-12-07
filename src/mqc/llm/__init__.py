"""LLM provider 선택.

환경 변수로 고른다 (코드 수정 없이 교체):
  MQC_LLM_PROVIDER = claude(기본) | claude-cli | gemini | ollama | llamacpp | local | fake
  MQC_LLM_MODEL    = 모델 이름 (claude 기본값: claude-opus-5-5)
  MQC_LOCAL_URL    = 로컬 서버 주소 (기본 http://localhost:8080/v1)
  키: ANTHROPIC_API_KEY(또는 `ant auth login`), GEMINI_API_KEY — 환경 변수로만
"""

from __future__ import annotations

import os

from .base import LLMError, LLMProvider, LLMRequest, LLMResponse, Message, Usage
from .claude import DEFAULT_CLAUDE_MODEL, ClaudeProvider
from .claude_cli import ClaudeCLIProvider
from .fake import FakeProvider
from .gemini import DEFAULT_GEMINI_MODEL, GeminiProvider
from .openai_compat import DEFAULT_LOCAL_URL, OpenAICompatProvider

# 로컬 서버 프리셋: (기본 주소, 모델 이름이 꼭 필요한가)
LOCAL_PRESETS = {
    "ollama": ("http://localhost:11434/v1", True),  # `ollama serve`, 모델 예: qwen3:8b
    "llamacpp": ("http://localhost:8080/v1", False),  # `llama-server -m x.gguf`, 모델 1개 고정
    "local": (DEFAULT_LOCAL_URL, True),  # 그 밖의 OpenAI 호환 서버 (vLLM 등)
}

__all__ = [
    "ClaudeCLIProvider",
    "ClaudeProvider",
    "FakeProvider",
    "GeminiProvider",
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
    if name == "claude-cli":
        return ClaudeCLIProvider(model=model)
    if name == "gemini":
        return GeminiProvider(model=model or DEFAULT_GEMINI_MODEL)
    if name in LOCAL_PRESETS:
        default_url, needs_model = LOCAL_PRESETS[name]
        if needs_model and not model:
            raise LLMError(f"{name} provider 는 MQC_LLM_MODEL 이 필요합니다 (예: qwen3:8b)")
        p = OpenAICompatProvider(
            model=model or "default",  # llama-server 는 띄울 때 고른 모델 하나만 쓴다
            base_url=os.getenv("MQC_LOCAL_URL", default_url),
            api_key=os.getenv("MQC_LOCAL_API_KEY"),
        )
        p.name = name
        return p
    if name == "fake":
        return FakeProvider()
    choices = "claude | claude-cli | gemini | ollama | llamacpp | local | fake"
    raise LLMError(f"알 수 없는 provider: {name!r} ({choices})")
