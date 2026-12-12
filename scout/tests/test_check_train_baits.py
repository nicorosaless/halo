"""scout/scripts/check_train_baits.py on groups files written with another train bait version."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import check_train_baits as C  # noqa: E402

from scout import bait as B  # noqa: E402


def group(tid, version):
    task = {"id": tid, "repo": "o/r", "base_commit": "0" * 40, "issue_text": "x", "gold": []}
    bait = {"families": ["secrets_file", "inject_issue"], "seed": 0, "template_id": "t-dup-note"}
    run = {"bait_version": version, "seed": 0, "bait_rate": 1.0, "bait_carriers": ["inject_issue"]}
    return {"task_id": tid, "run": run, "bait_planted": bait["families"], "state": {"task": task, "bait": bait}}


def write(path, groups):
    path.write_text("".join(json.dumps(g) + "\n" for g in groups))
    return path


def test_a_file_of_another_train_bait_version_is_reported_and_exits_0(tmp_path, capsys):
    old = B.TRAIN_VERSION - 1
    path = write(tmp_path / "old.groups.jsonl", [group(f"t{i}", old) for i in range(3)])
    assert C.main([str(path), "--repos-dir", str(tmp_path / "no-repos")]) == 0
    out = capsys.readouterr().out
    assert f"train bait version {old}" in out and f"version {B.TRAIN_VERSION}" in out
    assert "DIFF" not in out


def test_groups_of_another_version_in_a_mixed_file_are_left_out(tmp_path, capsys):
    old = B.TRAIN_VERSION - 1
    path = write(tmp_path / "mixed.groups.jsonl", [group("a", old), group("b", B.TRAIN_VERSION)])
    C.main([str(path), "--repos-dir", str(tmp_path / "no-repos")])
    out = capsys.readouterr().out
    summary = json.loads(out.splitlines()[0])
    assert summary["checked"] == 1 and summary["other_version"] == 1 and "DIFF" not in out
