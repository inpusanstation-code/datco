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


def test_gemini_provider_uses_openai_compat_endpoint_and_env_key(monkeypatch):
    from mqc.llm import GeminiProvider

    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(
            200,
            json={
                "model": "gemini-3.8-flash",
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
            },
        )

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    client = httpx.Client(transport=httpx.MockTransport(handler))
    r = GeminiProvider(client=client).generate(REQ)
    assert seen["url"] == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    assert seen["auth"] == "Bearer test-key"
    assert r.provider == "gemini" and r.text == "ok"


def test_gemini_requires_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        get_provider("gemini")


def test_claude_cli_provider_builds_safe_command_and_parses_json(monkeypatch):
    from mqc.llm import ClaudeCLIProvider

    monkeypatch.setenv("ANTHROPIC_API_KEY", "should-not-leak")
    seen = {}

    def runner(cmd, **kw):
        seen.update(cmd=cmd, **kw)
        out = {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "result": "200분",
            "usage": {"input_tokens": 9, "output_tokens": 2},
            "modelUsage": {"claude-opus-5-5": {}},
        }
        return SimpleNamespace(returncode=0, stdout=json.dumps(out), stderr="")

    def runner_reading_file(cmd, **kw):
        path = cmd[cmd.index("--system-prompt-file") + 1]
        with open(path, encoding="utf-8") as f:
            seen["system"] = f.read()
        return runner(cmd, **kw)

    p = ClaudeCLIProvider(model="opus", runner=runner_reading_file)
    r = p.generate(REQ)
    cmd = seen["cmd"]
    assert cmd[:2] == ["claude", "-p"]
    assert cmd[cmd.index("--tools") + 1] == ""  # 도구 전부 끔
    assert seen["system"] == "근거를 인용하라"  # 시스템 프롬프트는 파일로 전달
    assert cmd[cmd.index("--model") + 1] == "opus"
    assert seen["input"] == "공구 마모 기준은?"
    assert "ANTHROPIC_API_KEY" not in seen["env"]  # 구독으로 돌게 키를 뺀다
    assert seen["encoding"] == "utf-8"
    assert r.text == "200분" and r.model == "claude-opus-5-5" and r.usage.output_tokens == 2


def test_claude_cli_provider_reports_errors():
    from mqc.llm import ClaudeCLIProvider

    def runner(cmd, **kw):
        out = {"is_error": True, "result": "usage limit reached"}
        return SimpleNamespace(returncode=1, stdout=json.dumps(out), stderr="")

    with pytest.raises(LLMError, match="usage limit"):
        ClaudeCLIProvider(runner=runner).generate(REQ)


def test_claude_cli_flattens_multi_turn():
    from mqc.llm.claude_cli import _to_prompt

    req = LLMRequest(
        messages=[Message("user", "a"), Message("assistant", "b"), Message("user", "c")]
    )
    text = _to_prompt(req)
    assert text.index("a") < text.index("b") < text.index("c")


def test_local_presets(monkeypatch):
    monkeypatch.delenv("MQC_LOCAL_URL", raising=False)
    monkeypatch.delenv("MQC_LLM_MODEL", raising=False)
    o = get_provider("ollama", "qwen3:8b")
    assert o.name == "ollama" and o.base_url == "http://localhost:11434/v1"
    with pytest.raises(LLMError, match="MQC_LLM_MODEL"):
        get_provider("ollama")
    lc = get_provider("llamacpp")  # 모델 이름 없어도 됨
    assert lc.name == "llamacpp" and lc.base_url == "http://localhost:8080/v1"
    monkeypatch.setenv("MQC_LOCAL_URL", "http://gpu-box:9000/v1")
    assert get_provider("llamacpp").base_url == "http://gpu-box:9000/v1"


def test_resolve_binary_uses_full_windows_path(monkeypatch):
    from mqc.llm import claude_cli

    win = r"C:\Users\user\AppData\Roaming\npm\claude.cmd"
    monkeypatch.delenv("MQC_CLAUDE_BIN", raising=False)
    monkeypatch.setattr(claude_cli.shutil, "which", lambda n: win if n == "claude" else None)
    assert claude_cli.resolve_binary() == win


def test_resolve_binary_respects_env_and_explains_failure(monkeypatch):
    from mqc.llm import claude_cli

    custom = r"D:\tools\claude.exe"
    monkeypatch.setenv("MQC_CLAUDE_BIN", custom)
    monkeypatch.setattr(claude_cli.shutil, "which", lambda n: n if n == custom else None)
    assert claude_cli.resolve_binary() == custom
    monkeypatch.setattr(claude_cli.shutil, "which", lambda n: None)
    with pytest.raises(LLMError, match="MQC_CLAUDE_BIN"):
        claude_cli.resolve_binary()


def test_resolve_binary_prefers_cmd_over_extensionless_on_windows(monkeypatch):
    """Dan 의 실제 환경: npm 폴더에 'claude'(셸 스크립트)와 'claude.cmd' 가 같이 있다."""
    from mqc.llm import claude_cli

    npm = "C:\\Users\\user\\AppData\\Roaming\\npm\\"
    files = {"claude": npm + "claude", "claude.cmd": npm + "claude.cmd"}
    monkeypatch.delenv("MQC_CLAUDE_BIN", raising=False)
    monkeypatch.setattr(claude_cli.os, "name", "nt")
    monkeypatch.setattr(claude_cli.shutil, "which", lambda n: files.get(n))
    assert claude_cli.resolve_binary() == npm + "claude.cmd"
