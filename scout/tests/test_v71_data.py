"""The v7.1 data files on disk (scout.train.v71_rows) pass the audit on every row with no merged turn anywhere; the
exploration rows are the v7 control file's line for line; the weighted files repeat each row exactly its task's
big4x_nonpy2x weight; the pilot files are cut to the v7 pilot ids. Skips when the data is not on this machine
(V71_DIR, default ~/.cache/halo-scout/v7.1). Reads the groups files for the stored baits: about a minute per model."""

import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import pytest

from scout.train import v7_audit as AU
from scout.train import v7_rows as V7
from scout.train import v71_rows as V71

C = Path(os.environ.get("HALO_SCOUT_CACHE", Path.home() / ".cache/halo-scout"))
V7D = Path(os.environ.get("V7_DIR", C / "v7"))
V = Path(os.environ.get("V71_DIR", C / "v7.1"))
INPUTS = {
    "qwen9b": [C / "round2/qwen9b_x1.groups.jsonl", C / "round2/qwen9b_x2_t34.groups.jsonl", C / "round2/qwen9b_f2.groups.jsonl"],
    "ministral": [C / "ministral/ministral_x1.groups.jsonl", C / "ministral/ministral_x2_t34.groups.jsonl", C / "ministral/ministral_f1.groups.jsonl"],
}
KINDS = ("grpo", "finals.grpo", "sft")
PREFIXES = [p for p in INPUTS if all((V / f"{p}_v71.{k}.rows.jsonl").exists() for k in KINDS)]
pytestmark = pytest.mark.skipif(not PREFIXES, reason=f"no v7.1 rows under {V}")


def _base(prefix, kind):
    return V / f"{prefix}_v71.{kind}.rows.jsonl"


@pytest.fixture(scope="module")
def context():
    excluded = AU.MT.read_ids(V7D / "excluded_all.txt")
    dev_ids, dev_repos = AU._ids_and_repos(C / "dev.jsonl")
    ev_ids, ev_repos = AU._ids_and_repos(C / "eval.jsonl")
    sl_ids, sl_repos = AU._ids_and_repos(V7D / "dev_large.jsonl")
    repo_of = {}
    with open(C / "train.jsonl", encoding="utf-8") as f:
        for line in f:
            t = json.loads(line)
            repo_of[t["id"]] = t["repo"]
    return excluded, dev_ids | ev_ids | sl_ids, dev_repos | ev_repos | sl_repos, repo_of


@pytest.mark.timeout(900)
@pytest.mark.parametrize("prefix", PREFIXES)
def test_every_row_passes_the_audit_without_a_merged_turn(prefix, context):
    excluded, banned_ids, banned_repos, repo_of = context
    baits, branches = AU.read_groups(INPUTS[prefix])
    assert baits, "no baited task found in the groups files"
    for kind in KINDS:
        path = _base(prefix, kind)
        rep = AU.audit_file(path, "sft" if kind == "sft" else "grpo", excluded, banned_ids, banned_repos, repo_of, baits, no_merged=True)
        assert rep["counts"]["rows"] > 0
        assert not rep["counts"].get("failed"), (path.name, rep["failures"][:5])
        assert not rep["counts"].get("checked_merged"), path.name
        assert rep["counts"].get("checked_supported", 0) > 0, path.name


def _lines(path):
    with open(path, encoding="utf-8") as f:
        return [x.rstrip("\n") for x in f if x.strip()]


@pytest.mark.parametrize("prefix", PREFIXES)
def test_exploration_rows_are_the_v7_control_rows_and_finals_are_the_rest(prefix):
    grpo = _lines(_base(prefix, "grpo"))
    finals = _lines(_base(prefix, "finals.grpo"))
    control = [x for x in _lines(V7D / f"{prefix}_v7.control.rows.jsonl") if json.loads(x)["turn"] is not None]
    explore = [x for x in grpo if json.loads(x)["turn"] is not None]
    assert Counter(explore) == Counter(control)
    assert Counter(grpo) == Counter(control) + Counter(finals)
    assert all(json.loads(x)["turn"] is None for x in finals)
    sft = [json.loads(x) for x in _lines(_base(prefix, "sft"))]
    assert all(r["after"] == "user" and r["extra_kind"] == "supported" for r in sft)  # one marker, one SFT run


@pytest.mark.parametrize("prefix", PREFIXES)
def test_weighted_files_repeat_rows_by_task_weight_and_pilots_use_the_v7_ids(prefix):
    info = V7.task_info(C / "train.jsonl")
    pilot_ids = set((V7D / "pilot" / f"{prefix}_pilot_task_ids.txt").read_text().split())
    assert len(pilot_ids) == 500
    for kind in KINDS:
        base = _lines(_base(prefix, kind))
        weighted = _lines(V / f"{prefix}_v71.{kind}.weighted.rows.jsonl")
        want = Counter()
        for x in base:
            want[x] += V71.weight(info[json.loads(x)["task_id"]])
        assert Counter(weighted) == want, kind
        for name in (f"{prefix}_v71.pilot.{kind}.rows.jsonl", f"{prefix}_v71.pilot.{kind}.weighted.rows.jsonl"):
            cut = _lines(V / "pilot" / name)
            full = base if ".weighted." not in name else weighted
            assert Counter(cut) == Counter(x for x in full if json.loads(x)["task_id"] in pilot_ids), name


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_the_manifest_matches_the_files():
    m = V / "MANIFEST.json"
    if not m.exists():
        pytest.skip("no MANIFEST.json yet")
    for e in json.loads(m.read_text())["files"]:
        if e["file"].endswith(".rows.jsonl"):
            assert _sha(V / e["file"]) == e["sha256"], e["file"]
