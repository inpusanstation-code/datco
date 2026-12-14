from mqc.tracking import Run, Tracker


def test_tracker_appends_runs_including_failures(tmp_path):
    t = Tracker(tmp_path / "runs.jsonl")
    t.log(Run(name="a", hypothesis="h", metrics={"pr_auc": 0.5}, status="success"))
    t.log(Run(name="b", hypothesis="h", status="failed", conclusion="데이터 누수 발견"))
    runs = t.runs()
    assert [r["name"] for r in runs] == ["a", "b"]
    assert runs[1]["status"] == "failed" and runs[1]["conclusion"] == "데이터 누수 발견"
    assert runs[0]["run_id"] != runs[1]["run_id"]


def test_git_commit_ignores_result_files(tmp_path, monkeypatch):
    import subprocess

    from mqc.tracking import _git_commit

    monkeypatch.chdir(tmp_path)
    run = lambda *a: subprocess.run(["git", *a], check=True, capture_output=True)  # noqa: E731
    run("init", "-q")
    run("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "x")
    (tmp_path / "experiments").mkdir()
    (tmp_path / "experiments" / "runs.jsonl").write_text("{}\n")
    assert not _git_commit().endswith("-dirty")  # 실험 기록만 바뀜 → 깨끗
    (tmp_path / "model.py").write_text("x = 1\n")
    assert _git_commit().endswith("-dirty")  # 코드가 바뀜 → dirty


def test_md_table():
    import pandas as pd

    from mqc.report import md_table

    assert md_table(pd.DataFrame({"a": [1], "b": ["x"]})) == "| a | b |\n|---|---|\n| 1 | x |"


def test_md_to_html_basic_blocks():
    from mqc.report import md_to_html

    out = md_to_html("# 제목\n\n- **굵게** `코드`\n\n> 인용\n\n| a | b |\n|---|---|\n| 1 | <x> |\n")
    assert "<h1>제목</h1>" in out and "<strong>굵게</strong>" in out and "<code>코드</code>" in out
    assert "<blockquote>인용</blockquote>" in out
    assert "<th>a</th>" in out and "<td>&lt;x&gt;</td>" in out  # HTML 은 이스케이프
