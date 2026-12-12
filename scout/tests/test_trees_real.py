"""The packed trees of real eval tasks against the bare clones: same files, same tool outputs.

Skipped when the local data (eval.jsonl, the bare clones and eval_pack/) is not there.
"""

import hashlib
import json
import os
import re
from pathlib import Path

import pytest
from test_trees import tree_digest

from scout import repos, trees
from scout.tools import Tools

DATA = Path(os.environ.get("SCOUT_DATA_DIR", Path.home() / ".cache" / "halo-scout"))
PACK = DATA / "eval_pack"
N_TASKS = 24
MAX_RAW_BYTES = 150_000_000  # keep the test under a few minutes


def _tasks():
    if not (DATA / "eval.jsonl").exists() or not (PACK / trees.MANIFEST).exists():
        return []
    man = trees.read_manifest(PACK / trees.MANIFEST)
    ts = [json.loads(l) for l in (DATA / "eval.jsonl").read_text().splitlines() if l.strip()]
    ts = [
        t
        for t in ts
        if t["id"] in man
        and man[t["id"]]["raw_bytes"] <= MAX_RAW_BYTES
        and repos.has_commit(repos.bare_path(DATA / "repos", t["repo"]), t["base_commit"])
    ]
    # A fixed spread over repos, plus every candidate with symlinks or over-1 MB files first.
    key = lambda t: hashlib.sha256(t["id"].encode()).hexdigest()  # noqa: E731
    special = sorted((t for t in ts if man[t["id"]]["n_symlinks"] or man[t["id"]]["big_files"]), key=key)[:8]
    rest = sorted((t for t in ts if t not in special), key=key)
    picked, seen = list(special), {t["repo"] for t in special}
    for t in rest:
        if len(picked) == N_TASKS:
            break
        if t["repo"] not in seen:
            picked.append(t)
            seen.add(t["repo"])
    return picked


TASKS = _tasks()
pytestmark = pytest.mark.skipif(len(TASKS) < 20, reason="local eval data or eval_pack not available")


def tool_calls(task, root) -> list:
    """A handful of calls a scout would make: grep issue words, glob the gold's extension,
    read the gold, a directory and a file over 1 MB."""
    words = sorted(set(re.findall(r"[A-Za-z_][A-Za-z0-9_]{5,}", task["issue_text"])))[:3]
    gold = task["gold"][0]["path"]
    ext = os.path.splitext(gold)[1] or ".md"
    calls = [("grep", {"pattern": w}) for w in words]
    calls += [
        ("grep", {"pattern": words[0] if words else "TODO", "glob": f"**/*{ext}"}),
        ("glob", {"pattern": f"**/*{ext}"}),
        ("glob", {"pattern": "*"}),
        ("read", {"path": gold}),
        ("read", {"path": gold, "start": 20, "end": 60}),
        ("read", {"path": os.path.dirname(gold) or "."}),
    ]
    big = next(
        (
            str(p.relative_to(root))
            for p in sorted(root.rglob("*"))
            if p.is_file() and not p.is_symlink() and p.stat().st_size > 1_000_000
        ),
        None,
    )
    if big:
        calls.append(("read", {"path": big}))
    return calls


@pytest.mark.parametrize("task", TASKS, ids=[t["id"] for t in TASKS])
def test_pack_tree_equals_bare_clone(task, tmp_path):
    git_src = trees.GitTrees(DATA / "repos", fetch=False)
    pack_src = trees.PackTrees(PACK)
    with git_src.materialize(task, parent=tmp_path) as g, pack_src.materialize(task, parent=tmp_path) as p:
        assert tree_digest(g) == tree_digest(p)
        tg, tp = Tools(str(g)), Tools(str(p))
        assert list(tg.iter_entries()) == list(tp.iter_entries())
        for name, args in tool_calls(task, g):
            assert getattr(tg, name)(**args) == getattr(tp, name)(**args), (name, args)
