import json

import pytest

from scout.train import combine_rows as C


def _final(i):
    return {
        "task_id": f"f{i}",
        "prompt": [],
        "completions": [[]],
        "rewards": [0.1],
        "tools": None,
        "canonical": [True],
        "n_distinct_rewards": 1,
    }


def _explore(i):
    return {**_final(i), "task_id": f"x{i}", "tools": "[]", "turn": 1 + i % 4}


def test_every_row_gets_the_same_columns_in_the_same_order():
    rows = C.combine([[_final(i) for i in range(5)], [_explore(i) for i in range(5)]])
    assert all(tuple(row) == C.COLUMNS for row in rows)
    assert {row["turn"] for row in rows if row["task_id"].startswith("f")} == {None}
    assert sorted(row["task_id"] for row in rows) == sorted([f"f{i}" for i in range(5)] + [f"x{i}" for i in range(5)])


def test_the_shuffle_is_seeded_and_mixes_the_kinds_into_the_first_block():
    lists = [[_final(i) for i in range(400)], [_explore(i) for i in range(400)]]
    a, b = C.combine(lists, seed=3), C.combine(lists, seed=3)
    assert [r["task_id"] for r in a] == [r["task_id"] for r in b]
    assert [r["task_id"] for r in a] != [r["task_id"] for r in C.combine(lists, seed=4)]
    assert C.first_block_has_every_kind(a)
    assert not C.first_block_has_every_kind(
        lists[0] and [{**r, "turn": None} for r in lists[0]] + [{**r} for r in lists[1]]
    )


def test_a_row_with_an_unknown_or_missing_column_is_refused():
    with pytest.raises(ValueError, match="unknown"):
        C.combine([[{**_final(0), "extra": 1}]])
    row = _final(0)
    del row["rewards"]
    with pytest.raises(ValueError, match="missing"):
        C.combine([[row]])


def test_cli_writes_the_file_and_a_summary(tmp_path, capsys):
    (tmp_path / "f.jsonl").write_text("".join(json.dumps(_final(i)) + "\n" for i in range(300)))
    (tmp_path / "x.jsonl").write_text("".join(json.dumps(_explore(i)) + "\n" for i in range(300)))
    assert C.main([str(tmp_path / "f.jsonl"), str(tmp_path / "x.jsonl"), "--out", str(tmp_path / "o.jsonl")]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["rows"] == 600 and summary["rows_by_kind"]["final"] == 300
    assert len((tmp_path / "o.jsonl").read_text().splitlines()) == 600


def test_shaped_rows_keep_their_analysis_columns_and_other_rows_get_nulls():
    shaped = {**_explore(0), "rewards_final": [0.2], "coverage": [[1.0, 0.5]]}
    rows = {row["task_id"]: row for row in C.combine([[_final(0)], [shaped]])}
    assert rows["x0"]["rewards_final"] == [0.2] and rows["x0"]["coverage"] == [[1.0, 0.5]]
    assert rows["f0"]["rewards_final"] is None and rows["f0"]["coverage"] is None
