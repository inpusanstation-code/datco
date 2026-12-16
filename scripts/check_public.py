"""public 전환 전 자동 점검 (PLAN 8장 체크리스트 중 기계가 확인할 수 있는 것).

실행: uv run python scripts/check_public.py   → 문제가 있으면 종료 코드 1
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

SECRET = re.compile(
    r"sk-ant-[A-Za-z0-9_-]{10,}"  # Anthropic
    r"|AIza[0-9A-Za-z_-]{30,}"  # Google
    r"|gh[pousr]_[A-Za-z0-9]{30,}"  # GitHub 토큰
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|(?i:api[_-]?key)\s*[:=]\s*['\"][A-Za-z0-9_-]{16,}['\"]"
)
COMPANY = re.compile(r"닷코|datco", re.I)
COMPANY_OK = {"docs/PLAN.md", "docs/WORKLOG.md"}  # 기획 배경으로 일부러 남김


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], capture_output=True, text=True, encoding="utf-8", check=True
    ).stdout


def main() -> int:
    problems: list[str] = []
    # 1) 키: 현재 파일이 아니라 git 기록 전체(모든 브랜치, 지워진 줄 포함)
    for line in git("log", "--all", "-p", "--format=commit %H").splitlines():
        if line.startswith(("+", "-")) and SECRET.search(line):
            problems.append(f"키로 보이는 문자열이 git 기록에 있음: {line[:80]}")
    # 2) 올리면 안 되는 파일
    tracked = git("ls-files").splitlines()
    for f in tracked:
        if (
            f.startswith(("data/raw/", "data/processed/"))
            or Path(f).name == ".env"
            or f.endswith(".csv")
        ):
            problems.append(f"올리면 안 되는 파일이 추적 중: {f}")
    # 3) 가상 문서 표시
    for f in sorted(Path("data/corpus").glob("*.md")):
        if "synthetic: true" not in f.read_text(encoding="utf-8"):
            problems.append(f"가상 문서 표시 없음: {f}")
    # 4) 회사 이름
    for f in tracked:
        if f in COMPANY_OK or f == "scripts/check_public.py" or not Path(f).is_file():
            continue
        if COMPANY.search(Path(f).read_text(encoding="utf-8", errors="ignore")):
            problems.append(f"회사 이름이 들어 있음: {f}")
    # 5) 라이선스, 데이터 출처
    if not Path("LICENSE").exists():
        problems.append("LICENSE 파일 없음")
    if "CC BY 4.0" not in Path("data/README.md").read_text(encoding="utf-8"):
        problems.append("data/README.md 에 데이터 라이선스 표기 없음")

    for p in problems:
        print("✗", p)
    print("문제 없음 ✓" if not problems else f"문제 {len(problems)}건")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
