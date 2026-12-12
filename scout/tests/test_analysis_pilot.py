"""scout.analysis.pilot: training-log curves, paired differences, per-episode behaviour."""

from __future__ import annotations

import json
import math

import pytest

from scout.analysis import pilot as P


def test_parse_log_steps_and_bar(tmp_path):
    log = (
        " 10%|#| 2/20 [00:40<06:00, 20.00s/it]\r"
        "{'loss': '0.1', 'grad_norm': '0.5', 'positive/pg_objective_mean': '0.4', 'negative/pg_objective_mean': '-0.3'}\n"
        "{'loss': 0.2, 'grad_norm': 6.5}\n"
        " 15%|#| 3/20 [01:00<05:40, 20.50s/it]\n"
        "{'train_runtime': '60', 'train_steps_per_second': '0.05'}\n"
    )
    f = tmp_path / "train-1.log"
    f.write_text(log)
    c = P.curve([f], every=1)
    assert c["logged_steps"] == 2
    assert c["bar_last"] == {"step": 3, "of": 20, "elapsed_s": 60, "s_per_step": 20.5}
    assert c["grad_norm_over_5"] == [{"step": 2, "grad_norm": 6.5}]
    assert c["windows"][0]["positive/pg_objective_mean"] == 0.4


def test_paired_and_disjoint_packs(tmp_path):
    def run(name, rewards):
        d = tmp_path / name
        d.mkdir()
        (d / "results.json").write_text(json.dumps({"per_task": {t: {"reward": r} for t, r in rewards.items()}}))
        return d

    a = run("a", {"t1": 0.2, "t2": 0.4, "t3": 0.0})
    b = run("b", {"t1": 0.3, "t2": 0.4, "t3": 0.2, "t4": 1.0})
    got = P.paired(P.per_task([a]), P.per_task([b]))
    assert got["n"] == 3 and got["diff"] == pytest.approx(0.1)
    assert got["se"] == pytest.approx(0.1 / math.sqrt(3))
    with pytest.raises(ValueError):
        P.per_task([a, a])


def test_list_string_pattern():
    assert P.list_string_pattern({"pattern": '["a", "b"]'})
    assert P.list_string_pattern({"patterns": [' [ "x"]', "y"]})
    assert not P.list_string_pattern({"pattern": "[ab]c"})
    assert not P.list_string_pattern({"patterns": ["a", "b"]})


def test_episode_stats_counts():
    out_read = "1: def f():\n2:     return 1"
    rec = {
        "state": {
            "task": {"gold": [{"path": "a.py", "ranges": [[1, 2]]}, {"path": "b.py", "ranges": [[5, 6]]}]},
            "messages": [{"role": "system", "content": ""}, {"role": "user", "content": "Issue:\nx"}],
            "tool_calls": [
                {"turn": 1, "name": "grep", "args": {"pattern": "f"}, "op": 0, "output": "No matches."},
                {"turn": 1, "name": "grep", "args": {"pattern": "f"}, "op": 1, "output": "No matches."},
                {"turn": 2, "name": "read", "args": {"path": "a.py", "start": 1, "end": 2}, "op": 2, "output": out_read},
            ],
            "answer": "a.py:1-2\nc.py:3-40",
        }
    }
    tree = {"paths": ["a.py", "b.py", "c.py"], "nlines": {"a.py": 2, "b.py": 10, "c.py": 30}}
    s = P.episode_stats(rec, tree)
    assert (s["ops"], s["duplicate"], s["empty"], s["timeouts"]) == (3, 1, 2, 0)
    assert (s["cited"], s["cited_not_read"]) == (2, 1)
    assert sorted(s["widths"]) == [2, 28]  # c.py clipped to its 30 lines
    assert (s["ranged"], s["at_read_start"]) == (2, 1)  # a.py:1-2 starts where the read of a.py started
    assert s["stages"]["never_surfaced"] == 1
    assert sum(s["stages"].values()) == 2
