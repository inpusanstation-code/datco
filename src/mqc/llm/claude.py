"""Claude provider (기본값). 공식 anthropic SDK 를 사용한다."""

from __future__ import annotations

import time

from .base import LLMError, LLMRequest, LLMResponse, Usage

DEFAULT_CLAUDE_MODEL = "claude-opus-5-5"


class ClaudeProvider:
    name = "claude"

    def __init__(
        self,
        model: str = DEFAULT_CLAUDE_MODEL,
        effort: str = "medium",
        use_fallbacks: bool = True,
        client: object | None = None,
    ) -> None:
        self.model = model
        self.effort = effort
        self.use_fallbacks = use_fallbacks
        if client is None:
            try:
                import anthropic
            except ImportError as e:  # 선택 의존성
                raise LLMError("anthropic 패키지가 없습니다: `uv sync --extra claude`") from e
            # 자격 증명은 환경(ANTHROPIC_API_KEY 또는 `ant auth login`)에서 읽는다.
            client = anthropic.Anthropic()
        self._client = client

    def generate(self, request: LLMRequest) -> LLMResponse:
        kwargs: dict = {
            "model": self.model,
            "max_tokens": request.max_tokens,
            "messages": [{"role": m.role, "content": m.content} for m in request.messages],
            "output_config": {"effort": self.effort},
        }
        if request.system:
            kwargs["system"] = request.system
        if self.use_fallbacks:
            # 안전 분류기가 거절하면 서버가 다른 모델로 이어서 답하게 한다.
            kwargs["betas"] = ["server-side-fallback-2026-07-01"]
            kwargs["fallbacks"] = "default"

        start = time.perf_counter()
        try:
            resp = self._client.beta.messages.create(**kwargs)
        except Exception as e:
            raise LLMError(f"Claude 호출 실패: {e}") from e
        latency = time.perf_counter() - start

        text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
        return LLMResponse(
            text=text,
            model=resp.model,
            provider=self.name,
            usage=Usage(resp.usage.input_tokens, resp.usage.output_tokens),
            latency_s=latency,
            stop_reason=resp.stop_reason,
        )
