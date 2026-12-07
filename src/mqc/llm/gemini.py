"""Gemini provider.

Gemini 는 OpenAI 호환 주소를 제공한다. 그래서 로컬 모델용 OpenAICompatProvider 를
주소와 키만 바꿔 재사용한다. 새 코드는 이 파일 하나뿐이다.
문서: https://ai.google.dev/api/compatibility
"""

from __future__ import annotations

import os

import httpx

from .base import LLMError
from .openai_compat import OpenAICompatProvider

GEMINI_OPENAI_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"


class GeminiProvider(OpenAICompatProvider):
    name = "gemini"

    def __init__(
        self,
        model: str = DEFAULT_GEMINI_MODEL,
        api_key: str | None = None,
        timeout_s: float = 120.0,
        client: httpx.Client | None = None,
    ) -> None:
        # 키는 코드·파일에 쓰지 않고 환경 변수에서만 읽는다.
        api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise LLMError("GEMINI_API_KEY 가 없습니다 (read -rs GEMINI_API_KEY && export ...)")
        super().__init__(
            model=model,
            base_url=GEMINI_OPENAI_URL,
            api_key=api_key,
            timeout_s=timeout_s,
            client=client,
        )
