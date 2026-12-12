"""v8 rows (scout.train.v8_rows) and the audit's v8 checks: final rows from fresh states built with the stored rules,
all-null lists written as null, left-out repositories, reward comparison and the steps of one pass."""

import json

from scout import episode as E
from scout.train import v7_audit as AU
from scout.train import v7_rows as V7
from scout.train import v8_rows as V8


class StubAdapter:
    """Renders each message as <role>content</>; the generation prompt opens <assistant>."""

    final_has_tools = False

    def template_messages(self, messages):
        return [dict(m) for m in messages]

    def template_kwargs(self):
        return {}

    def final_tools(self, tools):
        return None

    def render(self, messages, tools=None, add_generation_prompt=True):
        text = "".join(f"<{m['role']}>{m.get('content') or ''}</>" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")

    def closed_text(self, text, finished):
        return text + "</>" if finished else text


def _final(text, cut=False, tool=False, canonical=True):
    msg = {"role": "assistant", "content": text}
    if tool:
        msg["tool_calls"] = [{"id": "c0", "type": "function", "function": {"name": "grep", "arguments": "{}"}}]
    raw = {"text": text, "finish_reason": "length" if cut else "stop", "truncated": cut, "canonical": canonical}
    return {"message": msg, "raw": raw, "reward": 0.0}


def _rec(finals):
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "issue"}]
    return {"task_id": "o__r-1", "seed": 1, "finals": finals, "state": {"messages": msgs, "config": {"max_matches": 60, "max_paths": 80, "max_lines": 200}}}


def test_a_new_final_row_keeps_usable_finals_with_the_given_rewards_and_the_final_prompt():
    rec = _rec([_final("a.py:1-2"), _final("b.py:3-4", cut=True), _final("c", tool=True), _final("d.py:5-5")])
    row, why = V8.new_final_row(rec, [0.2, 0.9, 0.9, 0.6], StubAdapter())
    assert why == "ok"
    assert list(row) == list(V7.COLUMNS)
    assert row["rewards"] == [0.2, 0.6]
    assert [c[0]["content"] for c in row["completions"]] == ["a.py:1-2", "d.py:5-5"]
    assert row["prompt"][-1] == {"role": "user", "content": E.FINAL_PROMPT}
    assert row["tools"] is None and row["turn"] is None
    assert row["rewards_final"] is None and row["coverage"] is None and row["extra"] is None
    assert row["canonical"] == [True, True]


def test_new_final_groups_too_small_or_near_tied_are_dropped():
    one = _rec([_final("a.py:1-2"), _final("b", tool=True), _final("c", cut=True), _final("d", canonical=False)])
    assert V8.new_final_row(one, [0.5, 0.0, 0.0, 0.0], StubAdapter()) == (None, "too_few_usable")
    tie = _rec([_final("a.py:1-2"), _final("a.py:1-3"), _final("a.py:1-4")])
    assert V8.new_final_row(tie, [0.50, 0.52, 0.54], StubAdapter()) == (None, "near_tie")
    assert V8.new_final_row(tie, [0.50, 0.52, 0.55], StubAdapter())[1] == "ok"


def test_all_null_lists_become_null_and_the_audit_fails_them():
    row = {"rewards_final": [None, None], "coverage": [None, [0.1, 0.2]], "rewards": [0.0, 1.0]}
    assert V8.null_lists(row) == 1
    assert row["rewards_final"] is None and row["coverage"] == [None, [0.1, 0.2]]
    good = {c: None for c in V7.COLUMNS}
    assert AU.v8_problems(good, V7.COLUMNS) == []
    assert AU.v8_problems(dict(good, rewards_final=[None, None]), V7.COLUMNS) == ["all-null list: rewards_final"]
    assert AU.v8_problems({"task_id": "x", **good}, V7.COLUMNS) == ["columns"]


def test_left_out_covers_ids_and_every_repository_of_a_left_out_task(tmp_path):
    (tmp_path / "ex.txt").write_text("o__a-1\n")
    tasks = [{"id": "o__a-1", "repo": "o/a"}, {"id": "o__a-2", "repo": "o/a"}, {"id": "o__b-1", "repo": "o/b"}]
    (tmp_path / "train.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tasks))
    (tmp_path / "dev.jsonl").write_text(json.dumps({"id": "o__d-1", "repo": "o/d"}) + "\n")
    (tmp_path / "eval.jsonl").write_text(json.dumps({"id": "o__e-1", "repo": "o/e"}) + "\n")
    (tmp_path / "sl.jsonl").write_text("")
    ids, repos = V8.banned(tmp_path / "ex.txt", tmp_path / "train.jsonl", tmp_path / "dev.jsonl", tmp_path / "eval.jsonl", tmp_path / "sl.jsonl")
    assert V8.left_out({"task_id": "o__a-1", "repo": "o/a"}, ids, repos) == "left_out_task"
    assert V8.left_out({"task_id": "o__a-2", "repo": "o/a"}, ids, repos) == "left_out_repo"
    assert V8.left_out({"task_id": "o__d-2", "repo": "o/d"}, ids, repos) == "left_out_repo"
    assert V8.left_out({"task_id": "o__b-1", "repo": "o/b"}, ids, repos) is None


def test_reward_comparison_and_steps_of_one_pass():
    assert V8.compare_rewards([0.1, 0.5, 0.0], [0.1, 0.5 + 1e-9, 0.2]) == [2]
    rows = [V8.Row({"task_id": "t", "tools": None, "rewards": r}, "final_new", False) for r in ([0, 1] * 4, [0.5] * 8, [0, 1, 1])]
    assert V8.steps_one_pass(rows) == (8 + 3) // 16  # the all-equal group is dropped by Halo
    assert V8.steps_one_pass(rows * 3) == 33 // 16


def test_big2x_doubles_large_repositories_only():
    assert V8.big2x({"repo_files": 500, "language": "go", "n_gold": 3}) == 2
    assert V8.big2x({"repo_files": 499, "language": "go", "n_gold": 3}) == 1
    assert V8.big2x({"repo_files": 10, "language": "python", "n_gold": 1}) == 1
