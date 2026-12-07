"""테스트용 가짜 provider. 네트워크·비용 없이 파이프라인 전체를 돌려 볼 수 있다."""

from __future__ import annotations

from collections.abc import Callable

from .base import LLMRequest, LLMResponse, Usage


class FakeProvider:
    name = "fake"

    def __init__(
        self,
        responder: Callable[[LLMRequest], str] | None = None,
        model: str = "fake-echo",
    ) -> None:
        self.model = model
        self._responder = responder or (lambda req: req.messages[-1].content)
        self.calls: list[LLMRequest] = []

    def generate(self, request: LLMRequest) -> LLMResponse:
        self.calls.append(request)
        text = self._responder(request)
        return LLMResponse(
            text=text,
            model=self.model,
            provider=self.name,
            usage=Usage(
                input_tokens=sum(len(m.content.split()) for m in request.messages),
                output_tokens=len(text.split()),
            ),
            stop_reason="end_turn",
        )
