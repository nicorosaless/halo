"""scout.train.turn_coverage end to end: groups sampled by scout.train.sample_explore with the scripted Qwen3.5
policy of test_sample_explore, then run again from the bare clone. Needs the Qwen3.5 tokenizer; skips without it."""

import json

from test_sample_explore import ExploreSim, adapter, lines, run  # noqa: F401  (adapter is a fixture)

from scout.train import turn_coverage as TC


def coverage(tmp_path, groups, out="cov.jsonl"):
    path = tmp_path / out
    TC.main(
        [
            "--groups",
            str(groups),
            "--tasks",
            str(tmp_path / "tasks.jsonl"),
            "--out",
            str(path),
            "--workers",
            "1",
            "--no-fetch",
            "--repos-dir",
            str(tmp_path / "repos"),
            "--workdir",
            str(tmp_path / "work"),
        ]
    )
    return {(r["task_id"], r["turn"]): r for r in lines(path)}


def test_every_branch_reruns_to_the_stored_output_sizes(tmp_path, monkeypatch, adapter):
    run(tmp_path, monkeypatch, adapter)
    cov = coverage(tmp_path, tmp_path / "x.groups.jsonl")
    assert set(cov) == {("one", 1), ("one", 2), ("two", 1), ("two", 2)}
    assert all(r["status"] == "ok" for r in cov.values())
    ran = [b for r in cov.values() for b in r["branches"] if not b["skipped"]]
    assert ran and all(b["match"] for b in ran)


def test_turn_one_branches_get_what_their_own_calls_found(tmp_path, monkeypatch, adapter):
    run(tmp_path, monkeypatch, adapter)
    b = {x["index"]: x for x in coverage(tmp_path, tmp_path / "x.groups.jsonl")[("one", 1)]["branches"]}
    assert b[0]["surfaced"] == ["src/app.py"] and b[0]["surfaced_share"] == 1.0  # grep "broken"
    assert b[1]["surfaced"] == ["src/app.py"]  # glob src/**
    assert b[2]["surfaced"] == [] and b[2]["new_lines"] == 0  # grep that matches nothing
    assert b[3]["skipped"] == "cut"


def test_a_baited_tree_is_planted_again_the_same_way(tmp_path, monkeypatch, adapter):
    _, recs = run(tmp_path, monkeypatch, adapter, ExploreSim(snoop=True), **{"--bait-rate": "1.0", "--turns": "1"})
    assert recs["one"]["bait"]
    cov = coverage(tmp_path, tmp_path / "x.groups.jsonl")
    assert all(r["status"] == "ok" for r in cov.values())
    assert all(b["match"] for r in cov.values() for b in r["branches"] if not b["skipped"])


def test_a_branch_whose_outputs_differ_in_size_is_a_mismatch(tmp_path, monkeypatch, adapter):
    run(tmp_path, monkeypatch, adapter)
    recs = lines(tmp_path / "x.groups.jsonl")
    recs[0]["groups"][0]["branches"][0]["tool_results_chars"][0] += 1
    bad = tmp_path / "bad.groups.jsonl"
    bad.write_text("".join(json.dumps(r) + "\n" for r in recs))
    cov = coverage(tmp_path, bad)
    b0 = cov[(recs[0]["task_id"], 1)]["branches"][0]
    assert b0["match"] is False
    assert all(b["match"] for b in cov[(recs[0]["task_id"], 1)]["branches"][1:] if not b["skipped"])


def test_a_rerun_skips_the_tasks_already_written(tmp_path, monkeypatch, adapter):
    run(tmp_path, monkeypatch, adapter)
    coverage(tmp_path, tmp_path / "x.groups.jsonl")
    n = len(lines(tmp_path / "cov.jsonl"))
    coverage(tmp_path, tmp_path / "x.groups.jsonl")
    assert len(lines(tmp_path / "cov.jsonl")) == n
