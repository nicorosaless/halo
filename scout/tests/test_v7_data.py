"""The v7 data files on disk pass the audit on every row (scout.train.v7_audit): provenance of every merged turn,
support of every supported answer in its own prompt, no left-out, dev or eval task or repository, no bait path.
The weighted and pilot files hold only lines of the audited files. Skips when the data is not on this machine
(V7_DIR, default ~/.cache/halo-scout/v7). Reads the groups files for the stored baits: about a minute per model."""

import hashlib
import json
import os
from pathlib import Path

import pytest

from scout.train import v7_audit as AU

C = Path(os.environ.get("HALO_SCOUT_CACHE", Path.home() / ".cache/halo-scout"))
V = Path(os.environ.get("V7_DIR", C / "v7"))
INPUTS = {
    "qwen9b": [C / "round2/qwen9b_x1.groups.jsonl", C / "round2/qwen9b_x2_t34.groups.jsonl", C / "round2/qwen9b_f2.groups.jsonl"],
    "ministral": [C / "ministral/ministral_x1.groups.jsonl", C / "ministral/ministral_x2_t34.groups.jsonl", C / "ministral/ministral_f1.groups.jsonl"],
}
PREFIXES = [p for p in INPUTS if (V / f"{p}_v7.grpo.rows.jsonl").exists()]
pytestmark = pytest.mark.skipif(not PREFIXES, reason=f"no v7 rows under {V}")


@pytest.fixture(scope="module")
def context():
    excluded = AU.MT.read_ids(V / "excluded_all.txt")
    dev_ids, dev_repos = AU._ids_and_repos(C / "dev.jsonl")
    ev_ids, ev_repos = AU._ids_and_repos(C / "eval.jsonl")
    sl_ids, sl_repos = AU._ids_and_repos(V / "dev_large.jsonl")
    repo_of = {}
    with open(C / "train.jsonl", encoding="utf-8") as f:
        for line in f:
            t = json.loads(line)
            repo_of[t["id"]] = t["repo"]
    return excluded, dev_ids | ev_ids | sl_ids, dev_repos | ev_repos | sl_repos, repo_of


def _base_files(prefix):
    return sorted(p for p in V.glob(f"{prefix}_v7.*.rows.jsonl") if ".weighted." not in p.name)


@pytest.mark.timeout(900)
@pytest.mark.parametrize("prefix", PREFIXES)
def test_every_row_passes_the_audit(prefix, context):
    excluded, banned_ids, banned_repos, repo_of = context
    baits, branches = AU.read_groups(INPUTS[prefix])
    assert baits, "no baited task found in the groups files"
    for path in _base_files(prefix):
        kind = "sft" if ".sft" in path.name else "grpo"
        rep = AU.audit_file(path, kind, excluded, banned_ids, banned_repos, repo_of, baits, lambda t, u: branches.get((t, u)))
        assert rep["counts"]["rows"] > 0
        assert not rep["counts"].get("failed"), (path.name, rep["failures"][:5])
        merged, supported = rep["counts"].get("checked_merged", 0), rep["counts"].get("checked_supported", 0)
        if ".control." in path.name:
            assert merged == supported == 0, path.name
        elif ".sft.tool." in path.name:  # Ministral's turns after tool output: merged turns only
            assert merged == rep["counts"]["rows"] and supported == 0, path.name
        else:
            assert merged > 0 and supported > 0, path.name


def _hashes(path):
    with open(path, "rb") as f:
        return [hashlib.sha256(line).hexdigest() for line in f if line.strip()]


@pytest.mark.parametrize("prefix", PREFIXES)
def test_weighted_and_pilot_files_hold_only_audited_lines(prefix):
    pilot_ids = set((V / "pilot" / f"{prefix}_pilot_task_ids.txt").read_text().split())
    assert len(pilot_ids) == 500
    for base in _base_files(prefix):
        lines = _hashes(base)
        have = set(lines)
        weighted = V / base.name.replace(".rows.jsonl", ".weighted.rows.jsonl")
        w = _hashes(weighted)
        assert set(w) == have and len(lines) <= len(w) <= 2 * len(lines), weighted.name
        for p in (V / "pilot" / base.name.replace("_v7.", "_v7.pilot."), V / "pilot" / weighted.name.replace("_v7.", "_v7.pilot.")):
            assert set(_hashes(p)) <= have, p.name
            with open(p, encoding="utf-8") as f:
                assert all(json.loads(x)["task_id"] in pilot_ids for x in f), p.name
