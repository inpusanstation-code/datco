from mqc.tracking import Run, Tracker


def test_tracker_appends_runs_including_failures(tmp_path):
    t = Tracker(tmp_path / "runs.jsonl")
    t.log(Run(name="a", hypothesis="h", metrics={"pr_auc": 0.5}, status="success"))
    t.log(Run(name="b", hypothesis="h", status="failed", conclusion="데이터 누수 발견"))
    runs = t.runs()
    assert [r["name"] for r in runs] == ["a", "b"]
    assert runs[1]["status"] == "failed" and runs[1]["conclusion"] == "데이터 누수 발견"
    assert runs[0]["run_id"] != runs[1]["run_id"]
