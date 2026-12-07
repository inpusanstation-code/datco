"""Claude Code CLI provider: API 키 없이 Claude 구독(Pro/Max)으로 돌린다.

로컬에 설치되어 로그인된 `claude` 명령을 '헤드리스(-p)'로 한 번씩 부른다.
비유: 직접 API 계약을 맺는 대신, 이미 가입한 구독 앱에 대신 물어보는 것.

한계: 구독 사용량 제한이 있어 수백 개 질문을 도는 대량 평가에는 맞지 않는다.
       호출마다 CLI 를 새로 띄우므로 느리다 (몇 초). 개발·데모용.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time

from .base import LLMError, LLMRequest, LLMResponse, Usage


def resolve_binary(binary: str | None = None) -> str:
    """claude 실행 파일의 전체 경로를 찾는다.

    Windows 에서 npm 으로 설치하면 `claude.cmd`, 네이티브 설치는 `claude.exe` 다.
    subprocess 에 그냥 "claude" 를 주면 Windows 는 확장자를 붙여 찾지 않아 실패한다(WinError 2).
    그래서 shutil.which 로 PATH 와 PATHEXT(.cmd/.exe)를 따져 실제 경로를 얻는다.
    """
    name = binary or os.getenv("MQC_CLAUDE_BIN") or "claude"
    found = None
    if os.name == "nt" and not os.path.splitext(name)[1]:
        # npm 폴더에는 확장자 없는 'claude'(셸 스크립트)도 있다 → 실행 가능한 쪽을 먼저 찾는다.
        for ext in (".exe", ".cmd", ".bat"):
            found = shutil.which(name + ext)
            if found:
                break
    found = found or shutil.which(name)
    if found is None:
        raise LLMError(
            f"claude 실행 파일을 찾지 못했습니다 ({name!r}). PATH 에 없다면 전체 경로를 "
            "MQC_CLAUDE_BIN 에 지정하세요. PowerShell 에서 경로 확인: (Get-Command claude).Source"
        )
    return found


def _to_prompt(request: LLMRequest) -> str:
    """대화 여러 턴을 CLI 에 줄 글 하나로 펼친다 (마지막이 사용자 질문)."""
    if len(request.messages) == 1:
        return request.messages[0].content
    names = {"user": "사용자", "assistant": "어시스턴트"}
    lines = [f"[{names[m.role]}]\n{m.content}" for m in request.messages]
    return "\n\n".join(lines) + "\n\n위 대화의 마지막 사용자 메시지에 답하라."


class ClaudeCLIProvider:
    name = "claude-cli"

    def __init__(
        self,
        model: str | None = None,  # 예: "opus", "sonnet". None 이면 CLI 기본값
        binary: str | None = None,  # None 이면 MQC_CLAUDE_BIN 또는 PATH 의 claude
        timeout_s: float = 300.0,
        runner=subprocess.run,
    ) -> None:
        self.model = model or "cli-default"
        self._model_arg = model
        self.binary = binary
        self.timeout_s = timeout_s
        self._run = runner

    def _command(self, binary: str, system_file: str | None) -> list[str]:
        cmd = [
            binary,
            "-p",
            "--output-format",
            "json",
            "--tools",
            "",  # 파일 읽기·명령 실행 도구를 전부 끈다: 순수 질의응답만
            "--max-turns",
            "1",
            "--no-session-persistence",  # 대화 기록을 디스크에 남기지 않는다
            "--strict-mcp-config",  # 개인 MCP 서버를 불러오지 않는다
        ]
        if system_file:
            # 인자로 직접 넘기지 않고 파일로: Windows 의 claude.cmd 는 cmd.exe 를 거치는데,
            # 프롬프트에 & | " 같은 글자가 있으면 명령이 깨질 수 있다.
            cmd += ["--system-prompt-file", system_file]
        if self._model_arg:
            cmd += ["--model", self._model_arg]
        return cmd

    def generate(self, request: LLMRequest) -> LLMResponse:
        binary = self.binary if self._run is not subprocess.run else resolve_binary(self.binary)
        env = dict(os.environ)
        # API 키가 환경에 있으면 CLI 가 구독 대신 API 과금을 쓴다 → 일부러 뺀다.
        env.pop("ANTHROPIC_API_KEY", None)
        start = time.perf_counter()
        try:
            # 빈 임시 폴더에서 실행: 레포의 CLAUDE.md 등이 답에 섞이지 않게.
            with tempfile.TemporaryDirectory() as cwd:
                system_file = None
                if request.system:
                    system_file = os.path.join(cwd, "system.txt")
                    with open(system_file, "w", encoding="utf-8") as f:
                        f.write(request.system)
                proc = self._run(
                    self._command(binary or "claude", system_file),
                    input=_to_prompt(request),  # 긴 문서도 넣을 수 있게 표준입력으로
                    capture_output=True,
                    text=True,
                    encoding="utf-8",  # Windows 기본(cp949)으로 읽으면 한국어가 깨진다
                    timeout=self.timeout_s,
                    env=env,
                    cwd=cwd,
                )
        except (OSError, subprocess.TimeoutExpired) as e:
            raise LLMError(f"claude CLI 실행 실패: {e}") from e
        latency = time.perf_counter() - start

        try:
            data = json.loads(proc.stdout)
        except json.JSONDecodeError as e:
            raise LLMError(
                f"claude CLI 출력 해석 실패 (exit {proc.returncode}): "
                f"{(proc.stderr or proc.stdout)[:300]}"
            ) from e
        if proc.returncode != 0 or data.get("is_error"):
            raise LLMError(f"claude CLI 오류: {data.get('result') or proc.stderr[:300]}")

        usage = data.get("usage") or {}
        models = list((data.get("modelUsage") or {}).keys())
        return LLMResponse(
            text=data.get("result", ""),
            model=models[0] if models else self.model,
            provider=self.name,
            usage=Usage(usage.get("input_tokens", 0), usage.get("output_tokens", 0)),
            latency_s=latency,
            stop_reason=data.get("stop_reason") or data.get("subtype"),
        )
