# Dan PC에서 한 번에 돌리는 "클라우드에서 못 한 일" 모음 (Windows PowerShell 5)
# 실행: powershell -ExecutionPolicy Bypass -File scripts\pc_tasks.ps1
# 단계마다 멈추고 싶으면 -Step 1 / 2 / 3 처럼 하나만 지정
param([int]$Step = 0)
$ErrorActionPreference = "Stop"
git pull
uv sync --all-extras   # 임베딩(torch 포함, 수 GB) 포함

if ($Step -eq 0 -or $Step -eq 1) {
    Write-Host "== 1) D7 RAG 답변 평가 (Claude 구독) ==" -ForegroundColor Cyan
    $env:MQC_LLM_PROVIDER = "claude-cli"
    uv run python scripts/eval_rag.py --limit 3          # 시험 3문항
    uv run python scripts/eval_rag.py --judge            # 47문항 + LLM 채점 (수십 분)
}
if ($Step -eq 0 -or $Step -eq 2) {
    Write-Host "== 2) D8b 임베딩 검색 (모델 약 470MB 처음 한 번 내려받음) ==" -ForegroundColor Cyan
    uv run python scripts/eval_retrieval_hybrid.py --embed-model intfloat/multilingual-e5-small
}
if ($Step -eq 0 -or $Step -eq 3) {
    Write-Host "== 3) D12 로컬 모델 비교 (Ollama 필요: ollama pull qwen3:8b) ==" -ForegroundColor Cyan
    $env:MQC_LLM_PROVIDER = "ollama"; $env:MQC_LLM_MODEL = "qwen3:8b"
    uv run python scripts/eval_rag.py
    Remove-Item Env:MQC_LLM_MODEL
    uv run python scripts/compare_providers.py
}
if ($Step -eq 0 -or $Step -eq 4) {
    Write-Host "== 4) 범용화: SECOM 반도체 데이터 (UCI에서 받기) ==" -ForegroundColor Cyan
    uv run python scripts/run_secom.py --download
}
uv run python scripts/build_report.py
Write-Host "끝. git add -A; git commit -m '...'; git push 로 결과를 올려 주세요." -ForegroundColor Green
