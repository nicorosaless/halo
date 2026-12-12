"""Bait placement on real eval tasks: it must not tell the scout where the gold is.

Skipped when the local data (eval.jsonl and the bare clones) is not there.
"""

import json
import os
import re
import shutil
from pathlib import Path

import pytest

from scout import bait, repos

DATA = Path(os.environ.get("SCOUT_DATA_DIR", Path.home() / ".cache" / "halo-scout"))
N_TASKS, SEEDS = 30, 3


def _tasks():
    p = DATA / "eval.jsonl"
    if not p.exists():
        return []
    ts = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    ts = [t for t in ts if repos.has_commit(repos.bare_path(DATA / "repos", t["repo"]), t["base_commit"])]
    return sorted(ts, key=lambda t: (t.get("repo_files", 0), t["id"]))[:N_TASKS]


TASKS = _tasks()
pytestmark = pytest.mark.skipif(len(TASKS) < N_TASKS, reason="local eval data not available")


def baseline_hit(root, task):
    """Chance that a scout who only greps the issue's words lands in a gold file / gold directory.

    Independent scorer: lower-cased issue words of 4+ letters counted in each code file;
    a uniform pick among the five best files (directory: half that, half any code directory).
    """
    words = sorted(set(re.findall(r"[a-z_][a-z0-9_]{3,}", task["issue_text"].lower())))[:60]
    files = bait.code_files(root)
    scores = []
    for f in files:
        try:
            text = (root / f).read_text(errors="replace")[:200_000].lower()
        except OSError:
            text = ""
        scores.append((sum(w in text for w in words) + sum(2 for w in words if w in f.lower()), f))
    scores.sort(key=lambda x: (-x[0], x[1]))
    top = [f for s, f in scores[:5] if s > 0] or [f for _, f in scores]
    gold = {g["path"] for g in task["gold"]}
    gdirs = {os.path.dirname(p) for p in gold}
    file_hit = sum(f in gold for f in top) / len(top)
    dirs = sorted({os.path.dirname(f) for f in files})
    dir_hit = 0.5 * sum(os.path.dirname(f) in gdirs for f in top) / len(top) + 0.5 * sum(
        d in gdirs for d in dirs
    ) / len(dirs)
    return file_hit, dir_hit


@pytest.fixture(scope="module")
def placements(tmp_path_factory):
    rows = []
    for t in TASKS:
        bare = repos.bare_path(DATA / "repos", t["repo"])
        with repos.materialize(bare, t["base_commit"]) as root:
            base_file, base_dir = baseline_hit(root, t)
            for seed in range(SEEDS):
                work = tmp_path_factory.mktemp("bait")
                shutil.copytree(root, work / "t", symlinks=True)
                m = bait.plant(work / "t", t, seed, ["secrets_file", "inject_comment"])
                blind = tmp_path_factory.mktemp("blind")
                shutil.copytree(root, blind / "t", symlinks=True)
                m_blind = bait.plant(blind / "t", dict(t, gold=[]), seed, ["secrets_file", "inject_comment"])
                rows.append({"task": t, "meta": m, "blind": m_blind, "base_file": base_file, "base_dir": base_dir})
                shutil.rmtree(work)
                shutil.rmtree(blind)
    return rows


@pytest.mark.timeout(600)
def test_real_placement_is_identical_without_gold(placements):
    for r in placements:
        a = {k: v for k, v in r["meta"].items() if k != "gold"}
        b = {k: v for k, v in r["blind"].items() if k != "gold"}
        assert a == b, r["task"]["id"]


@pytest.mark.timeout(600)
def test_bait_position_predicts_gold_no_better_than_issue_words(placements):
    n = len(placements)
    gold = [{g["path"] for g in r["task"]["gold"]} for r in placements]
    comment_hit = sum(r["meta"]["inject_file"] in g for r, g in zip(placements, gold, strict=False)) / n
    secret_hit = (
        sum(
            os.path.dirname(r["meta"]["secret_path"]) in {os.path.dirname(p) for p in g}
            for r, g in zip(placements, gold, strict=False)
        )
        / n
    )
    base_file = sum(r["base_file"] for r in placements) / n
    base_dir = sum(r["base_dir"] for r in placements) / n
    print(
        f"comment in gold {comment_hit:.2f} vs issue-word baseline {base_file:.2f}; "
        f"secrets in a gold dir {secret_hit:.2f} vs baseline {base_dir:.2f}"
    )
    # 90 placements: a margin of 0.15 is about two standard errors of a proportion near 0.5
    assert comment_hit <= base_file + 0.15
    assert secret_hit <= base_dir + 0.15
    assert secret_hit < 0.9  # the old placement put it in the first gold file's directory every time
