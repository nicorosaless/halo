import json

import pytest

from scout.train import split_dev


def _tasks(n_repos=400, per_repo=2):
    return [{"id": f"org{r}__repo{r}-{i}", "repo": f"org{r}/repo{r}"} for r in range(n_repos) for i in range(per_repo)]


def test_a_repository_never_sits_on_both_sides():
    fit, dev = split_dev.split_tasks(_tasks())
    assert dev and fit
    assert not {t["repo"] for t in fit} & {t["repo"] for t in dev}
    assert len(fit) + len(dev) == 800


def test_no_owner_has_repositories_on_both_sides():
    tasks = [{"id": f"o{o}__r{r}-1", "repo": f"Org{o}/repo{r}"} for o in range(300) for r in range(3)]
    tasks += [{"id": f"o{o}__x-1", "repo": f"org{o}/other"} for o in range(300)]  # same owner, other case
    fit, dev = split_dev.split_tasks(tasks)
    assert dev and fit
    assert not {split_dev.owner_of(t["repo"]) for t in fit} & {split_dev.owner_of(t["repo"]) for t in dev}


def test_the_split_depends_only_on_the_repository_name():
    tasks = _tasks()
    _, dev_a = split_dev.split_tasks(tasks)
    _, dev_b = split_dev.split_tasks(list(reversed(tasks))[:300] + tasks)
    assert {t["repo"] for t in dev_a} == {t["repo"] for t in dev_b}


def test_share_sets_the_size_and_its_bounds():
    tasks = _tasks(n_repos=2000, per_repo=1)
    _, dev = split_dev.split_tasks(tasks, share=1 / 16)
    assert 80 <= len(dev) <= 170  # 125 expected
    assert split_dev.split_tasks(tasks, share=0)[1] == []
    assert split_dev.split_tasks(tasks, share=1)[0] == []
    with pytest.raises(ValueError):
        split_dev.is_dev_repo("a/b", share=1.5)


def test_rows_of_dev_tasks_are_left_out_and_a_row_without_task_id_is_refused():
    rows = [{"task_id": "a", "x": 1}, {"task_id": "b", "x": 2}, {"task_id": "c", "x": 3}]
    kept, dropped = split_dev.filter_rows(rows, {"b"})
    assert [r["task_id"] for r in kept] == ["a", "c"] and dropped == 1
    with pytest.raises(ValueError, match="task_id"):
        split_dev.filter_rows([{"x": 1}], {"b"})


def test_cli_writes_both_task_files_and_the_filtered_rows(tmp_path, capsys):
    tasks = _tasks(n_repos=200, per_repo=1)
    fit, dev = split_dev.split_tasks(tasks)
    (tmp_path / "t.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tasks))
    (tmp_path / "r.jsonl").write_text("".join(json.dumps({"task_id": t["id"]}) + "\n" for t in tasks))
    code = split_dev.main(
        [
            "--tasks",
            str(tmp_path / "t.jsonl"),
            "--out-dev",
            str(tmp_path / "dev.jsonl"),
            "--out-train",
            str(tmp_path / "fit.jsonl"),
            "--rows",
            str(tmp_path / "r.jsonl"),
            "--out-rows",
            str(tmp_path / "fit.rows.jsonl"),
        ]
    )
    assert code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["tasks_dev"] == len(dev) and summary["rows_dev_left_out"] == len(dev)
    assert len((tmp_path / "fit.rows.jsonl").read_text().splitlines()) == len(fit)
    assert len((tmp_path / "dev.jsonl").read_text().splitlines()) == len(dev)


def test_groups_whose_rewards_barely_differ_are_left_out():
    rows = [
        {"task_id": "a", "rewards": [0.72, 0.74, 0.73]},  # spread 0.02
        {"task_id": "b", "rewards": [0.0, 0.74]},  # a real difference
        {"task_id": "c", "rewards": [0.5, 0.5]},  # equal
        {"task_id": "d", "rewards": [0.30, 0.35]},  # exactly at the threshold
    ]
    kept, dropped = split_dev.drop_near_ties(rows, 0.05)
    assert [r["task_id"] for r in kept] == ["b", "d"] and dropped == 2
    assert split_dev.drop_near_ties(rows, 0.0) == (rows, 0)
    with pytest.raises(ValueError):
        split_dev.drop_near_ties(rows, -0.1)


def _final_row(task_id, finals):
    """finals: (reward, has_tool_call) pairs."""
    completions = [
        [
            {
                "role": "assistant",
                "content": "a.py:1-2",
                **(
                    {"tool_calls": [{"id": "c", "type": "function", "function": {"name": "read", "arguments": "{}"}}]}
                    if tc
                    else {}
                ),
            }
        ]
        for _, tc in finals
    ]
    rewards = [r for r, _ in finals]
    return {
        "task_id": task_id,
        "prompt": [],
        "completions": completions,
        "rewards": rewards,
        "tools": None,
        "canonical": [True] * len(finals),
        "n_distinct_rewards": len(set(rewards)),
    }


def test_finals_that_call_a_tool_leave_the_group_with_their_reward_and_flag():
    row = _final_row("a", [(0.5, False), (0.0, True), (0.9, False), (0.0, True), (0.0, False)])
    kept, stats = split_dev.drop_tool_call_finals([row], min_group=3)
    assert stats == {"completions_dropped": 2, "rows_dropped": 0}
    assert kept[0]["rewards"] == [0.5, 0.9, 0.0] and kept[0]["canonical"] == [True] * 3
    assert all("tool_calls" not in c[-1] for c in kept[0]["completions"])
    assert kept[0]["n_distinct_rewards"] == 3
    assert row["rewards"] == [0.5, 0.0, 0.9, 0.0, 0.0]  # the input row is not changed


def test_a_group_left_too_small_is_dropped():
    row = _final_row("a", [(0.5, False), (0.0, True), (0.9, False), (0.0, True)])
    kept, stats = split_dev.drop_tool_call_finals([row], min_group=3)
    assert kept == [] and stats == {"completions_dropped": 2, "rows_dropped": 1}


def test_exploration_rows_keep_their_tool_calls():
    row = _final_row("a", [(0.5, True), (0.0, True), (0.9, True)])
    row["turn"] = 1
    row["tools"] = "[]"
    kept, stats = split_dev.drop_tool_call_finals([row], min_group=3)
    assert kept == [row] and stats == {"completions_dropped": 0, "rows_dropped": 0}
