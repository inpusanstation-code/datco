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
        binary: str = "claude",
        timeout_s: float = 300.0,
        runner=subprocess.run,
    ) -> None:
        self.model = model or "cli-default"
        self._model_arg = model
        self.binary = binary
        self.timeout_s = timeout_s
        self._run = runner

    def _command(self, request: LLMRequest) -> list[str]:
        cmd = [
            self.binary,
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
        if request.system:
            cmd += ["--system-prompt", request.system]
        if self._model_arg:
            cmd += ["--model", self._model_arg]
        return cmd

    def generate(self, request: LLMRequest) -> LLMResponse:
        binary = self.binary
        if self._run is subprocess.run:
            # Windows 에서는 claude.cmd / claude.exe 처럼 확장자가 붙어 있어 전체 경로로 찾아 둔다.
            binary = shutil.which(self.binary)
            if binary is None:
                raise LLMError(
                    "`claude` 명령이 없습니다. Claude Code 설치 후 `claude` 로 로그인하세요"
                )
        env = dict(os.environ)
        # API 키가 환경에 있으면 CLI 가 구독 대신 API 과금을 쓴다 → 일부러 뺀다.
        env.pop("ANTHROPIC_API_KEY", None)
        start = time.perf_counter()
        try:
            # 빈 임시 폴더에서 실행: 레포의 CLAUDE.md 등이 답에 섞이지 않게.
            with tempfile.TemporaryDirectory() as cwd:
                proc = self._run(
                    [binary, *self._command(request)[1:]],
                    input=_to_prompt(request),  # 긴 문서도 넣을 수 있게 표준입력으로
                    capture_output=True,
                    text=True,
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
