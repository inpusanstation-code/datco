"""LLM provider 인터페이스.

비유: 콘센트 규격. 어떤 가전(Claude, 로컬 모델, 테스트용 가짜 모델)이든
이 규격(`generate`)만 맞추면 나머지 코드는 바꾸지 않고 꽂아 쓸 수 있다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable

Role = Literal["user", "assistant"]


@dataclass(frozen=True)
class Message:
    role: Role
    content: str


@dataclass(frozen=True)
class LLMRequest:
    messages: list[Message]
    system: str | None = None
    max_tokens: int = 2048


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model: str
    provider: str
    usage: Usage = field(default_factory=Usage)
    latency_s: float = 0.0
    # 모델이 답을 거절했거나 길이 제한에 걸린 경우를 숨기지 않고 기록한다.
    stop_reason: str | None = None


class LLMError(RuntimeError):
    """provider 호출 실패. 원래 예외는 __cause__ 로 남긴다."""


@runtime_checkable
class LLMProvider(Protocol):
    name: str
    model: str

    def generate(self, request: LLMRequest) -> LLMResponse: ...
