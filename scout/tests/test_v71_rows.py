"""v7.1 rows (scout.train.v71_rows) and the audit's merged-turn check: the big4x_nonpy2x weights, the count of
exploration completions zeroed by the bait rule, and no merged turn in a v7.1 file."""

from scout.train import v7_audit as AU
from scout.train import v71_rows as V71
from scout.train import v7_rows as V7


def _t(files, lang, gold):
    return {"repo_files": files, "language": lang, "n_gold": gold, "repo": "o/r"}


def test_weights_are_per_task_four_for_large_two_for_non_python_multi_file():
    assert V71.weight(_t(500, "python", 1)) == 4
    assert V71.weight(_t(4000, "rust", 3)) == 4
    assert V71.weight(_t(499, "go", 2)) == 2
    assert V71.weight(_t(499, "python", 2)) == 1
    assert V71.weight(_t(10, "go", 1)) == 1
    info = {"a": _t(900, "go", 1), "b": _t(10, "go", 2), "c": _t(10, "python", 3)}
    rows = [V7.Line({"task_id": t, "tools": None, "prompt": [t]}) for t in "abc"]
    out = V71.weighted(rows, info, seed=1)
    assert sorted(r.task_id for r in out) == ["a"] * 4 + ["b"] * 2 + ["c"]
    assert V71.weighted(rows, info, seed=1)[0].text == out[0].text  # seeded


def test_zeroed_completions_counts_coverage_credit_removed_by_the_bait_rule():
    row = {
        "rewards": [0.5 * 0.4 + 0.25 * 0.5 + 0.25 * 0.2, 0.5 * 0.3, 0.0, 0.5 * 0.2],
        "rewards_final": [0.4, 0.3, 0.0, 0.2],
        "coverage": [[0.5, 0.2], [0.5, 0.0], [0.0, 0.0], [0.0, 0.0]],
    }
    assert V71.zeroed_completions(row) == 1  # the second: positive coverage, credit 0.5 x branch reward only


def test_the_audit_fails_any_merged_turn_in_a_v71_file():
    assert AU.merged_problems({"turn": 1, "extra": None, "extra_kind": None}, "grpo") == []
    assert AU.merged_problems({"turn": None, "extra": 8, "extra_kind": "supported"}, "grpo") == []
    assert AU.merged_problems({"turn": 2, "extra": 3, "extra_kind": "merged"}, "grpo") == ["merged turn"]
    assert AU.merged_problems({"turn": 2, "extra": 3, "extra_kind": None}, "grpo") == ["extra in an exploration row"]
    assert AU.merged_problems({"turn": 1, "extra_kind": "merged"}, "sft") == ["merged turn"]
    assert AU.merged_problems({"turn": None, "extra_kind": "supported"}, "sft") == []
