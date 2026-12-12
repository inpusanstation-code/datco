"""실험 기록기.

비유: 실험실 노트. 무엇을(설정) 했고 무엇이 나왔는지(지표)를, 실패한 것까지
한 줄씩 append 한다. 지우지 않는다. 나중에 '왜 이 방법을 골랐나'의 근거가 된다.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_LOG = Path("experiments/runs.jsonl")
RESULT_PATHS = ("experiments", "docs/results", "docs/DATA_CARD.md")


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
        # 실험 기록·결과표는 실험 도중 바뀌는 게 정상이라 '코드 변경'으로 치지 않는다.
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--", ".", *(f":!{p}" for p in RESULT_PATHS)],
            capture_output=True,
            text=True,
        )
        return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return None


@dataclass
class Run:
    name: str
    hypothesis: str  # 이 실험으로 확인하려는 것 (실험 전에 적는다)
    params: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    data: dict[str, Any] = field(default_factory=dict)  # 데이터 경로, 해시, 분할 정보
    status: str = "running"  # running | success | failed
    conclusion: str = ""  # 결과 해석. 실패면 원인
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    started_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    git_commit: str | None = field(default_factory=_git_commit)
    python: str = field(default_factory=platform.python_version)


class Tracker:
    def __init__(self, log_path: Path | None = None) -> None:
        # 테스트에서는 MQC_RUNS_LOG 로 진짜 실험 기록을 건드리지 않게 한다
        self.log_path = log_path or Path(os.getenv("MQC_RUNS_LOG", str(DEFAULT_LOG)))

    def log(self, run: Run) -> Run:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(run), ensure_ascii=False) + "\n")
        return run

    def runs(self) -> list[dict[str, Any]]:
        if not self.log_path.exists():
            return []
        with self.log_path.open(encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
