import json
from types import SimpleNamespace

import httpx
import pytest

from mqc.llm import (
    ClaudeProvider,
    FakeProvider,
    LLMError,
    LLMProvider,
    LLMRequest,
    Message,
    OpenAICompatProvider,
    get_provider,
)

REQ = LLMRequest(messages=[Message("user", "공구 마모 기준은?")], system="근거를 인용하라")


def test_fake_provider_satisfies_interface():
    p = FakeProvider(responder=lambda r: "답")
    assert isinstance(p, LLMProvider)
    assert p.generate(REQ).text == "답"
    assert p.calls == [REQ]


class _FakeAnthropic:
    def __init__(self):
        self.kwargs = None
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(
            content=[
                SimpleNamespace(type="thinking", thinking=""),
                SimpleNamespace(type="text", text="200분"),
            ],
            model=kwargs["model"],
            usage=SimpleNamespace(input_tokens=12, output_tokens=3),
            stop_reason="end_turn",
        )


def test_claude_provider_builds_request_and_reads_text_only():
    fake = _FakeAnthropic()
    r = ClaudeProvider(client=fake).generate(REQ)
    assert r.text == "200분" and r.provider == "claude"
    assert fake.kwargs["model"] == "claude-opus-5-5"
    assert fake.kwargs["system"] == "근거를 인용하라"
    assert fake.kwargs["fallbacks"] == "default"
    assert r.usage.output_tokens == 3


def test_claude_provider_wraps_errors():
    def boom(**_):
        raise RuntimeError("network")

    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=boom)))
    with pytest.raises(LLMError, match="network"):
        ClaudeProvider(client=client).generate(REQ)


def test_openai_compat_provider_sends_system_first():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "model": "qwen3-8b",
                "choices": [{"message": {"content": "200분"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 2},
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    p = OpenAICompatProvider(model="qwen3-8b", base_url="http://x/v1/", client=client)
    r = p.generate(REQ)
    assert seen["url"] == "http://x/v1/chat/completions"
    assert seen["body"]["messages"][0] == {"role": "system", "content": "근거를 인용하라"}
    assert r.text == "200분" and r.usage.input_tokens == 20 and r.stop_reason == "stop"


def test_openai_compat_provider_wraps_http_errors():
    client = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(500)))
    p = OpenAICompatProvider(model="m", base_url="http://x/v1", client=client)
    with pytest.raises(LLMError):
        p.generate(REQ)


def test_get_provider_from_env(monkeypatch):
    monkeypatch.setenv("MQC_LLM_PROVIDER", "fake")
    assert get_provider().name == "fake"
    monkeypatch.setenv("MQC_LLM_PROVIDER", "local")
    monkeypatch.delenv("MQC_LLM_MODEL", raising=False)
    with pytest.raises(LLMError, match="MQC_LLM_MODEL"):
        get_provider()
    monkeypatch.setenv("MQC_LLM_MODEL", "qwen3-8b")
    assert get_provider().name == "local"
    with pytest.raises(LLMError):
        get_provider("gpt")
