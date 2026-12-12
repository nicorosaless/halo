"""Paired report of the external benchmark on synthetic episodes."""

import pytest

from research.external.locbench import paired_report as PR


def ep(task, seed, reward, prompt="p"):
    return {
        "task_id": task,
        "seed": seed,
        "pass": "clean",
        "n_cited": 1,
        "metrics": {"reward": reward, "complete_and_tight": 0.0, "file_f1": reward, "file_precision": reward,
                    "file_recall": reward, "line_f05": 0.0},
        "state": {"messages": [{"role": "user", "content": prompt + task}], "config": {"max_turns": 4}},
    }


TASKS = [{"id": f"t{i}", "repo": f"o{i % 3}/r", "gold": [{"path": "a.py"}] * (1 + i % 2)} for i in range(12)]


def side(delta):
    return {(t["id"], s): ep(t["id"], s, 0.3 + delta + 0.01 * i) for i, t in enumerate(TASKS) for s in (0, 1)}


def test_gain_and_per_seed():
    rep = PR.compare(side(0.0), side(0.1), TASKS, [0, 1], n_boot=500)
    assert rep["verdict"] == "gain"
    row = rep["blocks"]["all"][0]
    assert row["metric"] == "reward" and row["diff"] == pytest.approx(0.1)
    assert rep["per_seed"]["0"]["tuned"] - rep["per_seed"]["0"]["base"] == pytest.approx(0.1)
    assert set(rep["blocks"]) == {"all", "one_gold_file", "several_gold_files"}


def test_no_difference_and_missing_reported():
    tuned = side(0.0)
    del tuned[("t0", 1)]
    rep = PR.compare(side(0.0), tuned, TASKS, [0, 1], n_boot=200)
    assert rep["verdict"] == "no detectable difference"
    assert rep["missing"]["tuned"] == [["t0", 1]]


def test_refuses_pairs_with_different_prompts():
    tuned = side(0.0)
    tuned[("t3", 0)] = ep("t3", 0, 0.3, prompt="other")
    with pytest.raises(SystemExit):
        PR.compare(side(0.0), tuned, TASKS, [0, 1], n_boot=10)
