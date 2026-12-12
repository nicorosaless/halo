"""Recompute the gold of a task file with the current rules, against the local clones.

For every task: gold from the stored patch (current is_source_path, deleted files as
file gold, insertion anchors clipped to the base file, files over MAX_GOLD_BYTES left
out), the neutral paths (every other existing file the patch touches), the
issue_names_* fields, and a drop when the gold no longer fits (1 to 6 files, at least
one with lines) or a gold file is empty at the base commit. Prints how many tasks
changed or were dropped. Mined task files must go through regold before use.

  python -m scout.data.regold ~/.cache/halo-scout/train.jsonl [--write] [--fetch]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter

from scout import repos as R
from scout.data.common import REPOS_DIR, gold_ok, naming_fields, read_jsonl, write_jsonl
from scout.patch import gold_from_patch, is_source_path, neutral_paths, parse_patch


def regold(task: dict, repos_dir, fetch: bool = False) -> tuple:
    """(new task or None, reason). Needs the base commit in the local bare clone."""
    if fetch:
        bare = R.ensure_commit(repos_dir, task["repo"], task["base_commit"], url=task.get("repo_url"))
    else:
        bare = R.bare_path(repos_dir, task["repo"])
        if not R.has_commit(bare, task["base_commit"]):
            return None, "base commit missing"
    paths = [p for p, info in parse_patch(task["patch"]).items() if not info["new"] and is_source_path(p)]
    stats = R.blob_stats(bare, task["base_commit"], paths)
    nl = {p: n for p, (n, _) in stats.items()}
    sizes = {p: b for p, (_, b) in stats.items()}
    gold = [g for g in gold_from_patch(task["patch"], nlines=nl, sizes=sizes) if g["path"] in nl]
    if not gold_ok(gold):
        return None, f"{len(gold)} gold files" if gold else "no gold file"
    if any(nl[g["path"]] == 0 for g in gold if not g.get("deleted")):
        return None, "gold on an empty file"
    out = dict(task, gold=gold, neutral=neutral_paths(task["patch"], gold))
    out.update(naming_fields(out))
    changed = gold != task["gold"] or out["neutral"] != task.get("neutral")
    return out, "changed" if changed else "same"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tasks")
    ap.add_argument("--repos-dir", default=str(REPOS_DIR))
    ap.add_argument("--write", action="store_true", help="rewrite the file (dropped tasks are removed)")
    ap.add_argument("--fetch", action="store_true", help="fetch missing base commits")
    a = ap.parse_args(argv)
    tasks = read_jsonl(a.tasks)
    by_id = {t["id"]: t for t in tasks}
    out, why, changed, dropped = [], Counter(), [], []
    for t in tasks:
        try:
            new, reason = regold(t, a.repos_dir, a.fetch)
        except RuntimeError as e:
            new, reason = None, f"git: {type(e).__name__}"
        why[reason] += 1
        if new is None:
            dropped.append({"id": t["id"], "why": reason})
            continue
        if reason == "changed":
            changed.append(t["id"])
        out.append(new)
    if a.write:
        write_jsonl(a.tasks, out)
    n_multi_before = sum(len(t["gold"]) > 1 for t in tasks)
    summary = {
        "tasks_before": len(tasks),
        "tasks_after": len(out),
        "changed": len(changed),
        "dropped": len(dropped),
        "reasons": dict(why),
        "multi_file_before": n_multi_before,
        "multi_file_after": sum(len(t["gold"]) > 1 for t in out),
        "with_deleted_gold": sum(any(g.get("deleted") for g in t["gold"]) for t in out),
        "gold_changed": sum(t["gold"] != o["gold"] for t in out for o in [by_id[t["id"]]]),
        "with_neutral_files": sum(bool(t["neutral"]) for t in out),
        "issue_names_some_gold": sum(t["issue_names_some_gold"] for t in out),
        "issue_names_all_gold": sum(t["issue_names_all_gold"] for t in out),
        "issue_names_gold_stem": sum(t["issue_names_gold_stem"] for t in out),
        "pure_search": sum(not (t["issue_names_some_gold"] or t["issue_names_gold_stem"]) for t in out),
        "examples_changed": changed[:10],
        "examples_dropped": dropped[:10],
        "written": a.write,
    }
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
