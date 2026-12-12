"""v7 rows (scout.train.v7_rows) and their audit (scout.train.v7_audit) on small rows: the near-tie rule, the
weights, the pilot cut, and the audit catching what it must catch."""

import json

from scout.train import merged_turns as MT
from scout.train import v7_audit as AU
from scout.train import v7_rows as V


def test_near_tie_rule_keeps_tied_samples_only_with_an_extra_above_them():
    assert V.keep_group([0.1, 0.3])
    assert not V.keep_group([0.3, 0.32])
    assert V.keep_group([0.3, 0.32], 0.5)  # samples tie, the extra is above every one of them
    assert not V.keep_group([0.3, 0.32], 0.33)  # above, but the group spans less than 0.05
    assert not V.keep_group([0.3, 0.32], 0.1)  # the samples tie and the extra is below them
    assert V.keep_group([0.1, 0.3], 0.0)  # the samples carry signal on their own
    assert V.keep_group([0.30, 0.35])  # 0.35 - 0.30 is 0.0499999... in floats


def _line(task_id, tools=None):
    return V.Line({"task_id": task_id, "tools": tools, "prompt": []})


def test_weights_double_heavy_tasks_and_the_pilot_is_stratified_and_seeded():
    rows = [_line("a"), _line("b"), _line("c", "[]")]
    out = V.weighted(rows, {"a", "c"}, seed=1)
    assert sorted(r.task_id for r in out) == ["a", "a", "b", "c", "c"]
    info = {}
    for i in range(200):
        info[f"t{i}"] = {"language": ["python", "go", "rust"][i % 3], "repo_files": 600 if i % 4 == 0 else 100, "n_gold": 1 + (i % 2)}
    a = V.pilot_tasks(list(info), info, 50, seed=3)
    assert len(a) == 50 and a == V.pilot_tasks(list(reversed(list(info))), info, 50, seed=3)
    assert a != V.pilot_tasks(list(info), info, 50, seed=4)
    big = sum(info[i]["repo_files"] >= 500 for i in a)
    assert 11 <= big <= 14  # a quarter of the tasks are large: about 12 or 13 of 50
    assert V.pilot_tasks(["t1", "t2"], info, 50, seed=3) == ["t1", "t2"]


def _msg(name, args):
    return {"role": "assistant", "content": "", "tool_calls": [{"id": "call_0", "type": "function", "function": {"name": name, "arguments": args}}]}


def _grpo(extra_msg, kind="merged", prompt=None):
    samples = [_msg("grep", {"pattern": "a"}), _msg("read", {"path": "src/x.py"})]
    return {
        "task_id": "t",
        "turn": 1,
        "prompt": prompt or [],
        "completions": [[samples[0]], [samples[1]], [extra_msg]],
        "rewards": [0.1, 0.2, 0.6],
        "canonical": [True, True, True],
        "extra": 2,
        "extra_kind": kind,
    }


def test_the_row_audit_catches_an_operation_no_sample_proposed_and_a_bait_path():
    good = MT.merged_message([{"name": "grep", "args": {"pattern": "a"}}, {"name": "read", "args": {"path": "src/x.py"}}], "qwen")
    assert AU.check_grpo_row(_grpo(good)) == []
    bad = MT.merged_message([{"name": "grep", "args": {"pattern": "b"}}], "qwen")
    assert AU.check_grpo_row(_grpo(bad)) == ["provenance"]
    assert AU.check_grpo_row(_grpo(good), bait={"x.py", "src/x.py"}) == ["bait: read"]
    row = _grpo(good)
    row["canonical"] = [True, False, True]
    assert AU.check_grpo_row(row) == ["not canonical"]


def test_the_row_audit_catches_an_unsupported_citation():
    prompt = [
        {"role": "user", "content": "issue"},
        _msg("read", json.dumps({"path": "a.py", "start": 2, "end": 3})),
        {"role": "tool", "content": "2: x\n3: y\n[lines 2-3 of 9]"},
        {"role": "user", "content": "answer now"},
    ]
    ok = {"role": "assistant", "content": "a.py:2-3"}
    assert AU.check_grpo_row(_grpo(ok, "supported", prompt)) == []
    bad = {"role": "assistant", "content": "a.py:2-4"}
    assert AU.check_grpo_row(_grpo(bad, "supported", prompt))[0].startswith("support: a.py:2-4")
    assert AU.check_grpo_row(_grpo(ok, "supported", prompt), bait={"a.py"}) == ["bait: cited"]
    sft = {"task_id": "t", "turn": None, "prompt": prompt + [ok], "extra_kind": "supported", "reward": 0.9, "samples_mean": 0.2}
    assert AU.check_sft_row(sft) == []
    assert AU.check_sft_row(dict(sft, reward=0.1)) == ["not above the mean"]
    assert AU.check_sft_row(dict(sft, prompt=prompt + [bad]))[0].startswith("support")
