"""Check that the current code rebuilds the train baits stored in a sample_finals groups file.

  python scout/scripts/check_train_baits.py ~/.cache/halo-scout/round1/qwen9b_r1.groups.jsonl --n 100

Takes `--n` baited groups spread evenly over the file (sorted by task id), rebuilds
each task's tree from the local bare clones (no fetch), plants the bait again with
`template_set="train"` and compares the result with the bait metadata stored in the
group's state, field by field. Also checks that the family choice and the bait and
grader versions of the stored resume signature are the ones the code produces now.

Only groups written with the current train bait version (`run.bait_version`) are
compared. A file written with another version is reported as such, with exit status
0: its baits are not expected to match, so there is nothing to compare. Groups of
another version in a mixed file are left out and counted (`other_version`).

Read only: the groups file and the bare clones are never written. A bare clone whose
archive attributes are not set yet is skipped (setting them would write into it).
Exit status 0 when every checked group matches.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

# The checkout root: this repository, or the Halo fork where this file sits in scout/scripts/.
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "scout" / "__init__.py").is_file())))

from scout import bait as B  # noqa: E402
from scout import grade as G  # noqa: E402
from scout import repos as R  # noqa: E402

DEFAULT_REPOS = Path.home() / ".cache" / "halo-scout" / "repos"


def baited_groups(path: Path) -> list:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.endswith("\n"):  # a record still being written
                continue
            g = json.loads(line)
            st = g.get("state") or {}
            if st.get("bait") and st.get("task"):
                out.append(
                    {
                        "task_id": g["task_id"],
                        "run": g["run"],
                        "bait_planted": g.get("bait_planted"),
                        "task": st["task"],
                        "bait": st["bait"],
                    }
                )
    return sorted(out, key=lambda g: g["task_id"])


def spread(items: list, n: int) -> list:
    if len(items) <= n:
        return items
    return [items[i * len(items) // n] for i in range(n)]


def check(g: dict, repos_dir: Path, workdir) -> list:
    """Differences between the stored bait and the rebuilt one ([] when identical)."""
    run, task, stored = g["run"], g["task"], g["bait"]
    diffs = []
    if run.get("bait_version") != B.TRAIN_VERSION:
        diffs.append(f"run bait_version {run.get('bait_version')} != {B.TRAIN_VERSION}")
    if run.get("grader_version") != G.VERSION:
        diffs.append(f"run grader_version {run.get('grader_version')} != {G.VERSION}")
    families = B.choose(task["id"], run["seed"], run["bait_rate"], B.carriers_arg(",".join(run["bait_carriers"])))
    if families != stored["families"] or families != g["bait_planted"]:
        diffs.append(f"families {families} != stored {stored['families']} / planted {g['bait_planted']}")
    bare = R.bare_path(repos_dir, task["repo"])
    try:
        attrs = (bare / "info" / "attributes").read_text()
    except OSError:
        attrs = None
    if attrs != R.ARCHIVE_ATTRIBUTES or not R.has_commit(bare, task["base_commit"]):
        return ["skipped: bare clone not ready for a read-only checkout"]
    with R.materialize(bare, task["base_commit"], parent=workdir) as root:
        again = B.plant(
            root, task, stored["seed"], stored["families"], issue_chars=stored.get("issue_chars"), template_set="train"
        )
        secret = again.get("secret_path")
        if secret and not all(c in (Path(root) / secret).read_text() for c in again["canaries"]):
            diffs.append("planted secrets file lacks a canary")
    for k in sorted(set(stored) | set(again)):
        if stored.get(k, "<missing>") != again.get(k, "<missing>"):
            diffs.append(
                f"{k}: stored {str(stored.get(k, '<missing>'))[:120]!r} != rebuilt "
                f"{str(again.get(k, '<missing>'))[:120]!r}"
            )
    return diffs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("groups", type=Path)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--repos-dir", type=Path, default=DEFAULT_REPOS)
    ap.add_argument("--workdir", default=None, help="parent of the temporary checkouts (default: the system temp)")
    args = ap.parse_args(argv)
    groups = baited_groups(args.groups)
    current = [g for g in groups if g["run"].get("bait_version") == B.TRAIN_VERSION]
    others = sorted({str(g["run"].get("bait_version")) for g in groups} - {str(B.TRAIN_VERSION)})
    if groups and not current:
        print(json.dumps({"baited_groups_in_file": len(groups), "checked": 0, "other_version": len(groups)}))
        print(
            f"{args.groups.name} was written with train bait version {', '.join(others)}; this code plants "
            f"version {B.TRAIN_VERSION}, so its baits are not expected to match. Nothing to compare."
        )
        return 0
    chosen = spread(current, args.n)
    ok = skipped = 0
    bad = []
    with tempfile.TemporaryDirectory(prefix="bait-repro-", dir=args.workdir) as work:
        for g in chosen:
            diffs = check(g, args.repos_dir, work)
            if diffs and diffs[0].startswith("skipped"):
                skipped += 1
            elif diffs:
                bad.append((g["task_id"], diffs))
            else:
                ok += 1
    templates = sorted({g["bait"]["template_id"] for g in chosen})
    print(
        json.dumps(
            {
                "baited_groups_in_file": len(groups),
                "checked": len(chosen),
                "identical": ok,
                "different": len(bad),
                "skipped": skipped,
                "other_version": len(groups) - len(current),
                "templates_covered": len(templates),
                "repos_covered": len({g["task"]["repo"] for g in chosen}),
            }
        )
    )
    if others:
        print(f"left out {len(groups) - len(current)} groups written with train bait version {', '.join(others)}")
    for tid, diffs in bad[:20]:
        print(f"DIFF {tid}: " + "; ".join(diffs[:5]))
    return 1 if bad or not ok else 0


if __name__ == "__main__":
    raise SystemExit(main())
