"""Sanity-check a task file against the local bare clones.

For every task: the base commit is present, every gold file exists at that commit,
ranges fall inside the file, and each line the patch deletes ("-" lines) has the
same text at the same line number of the base file. Prints a summary and the
distribution by language and by number of gold files.

  python -m scout.data.validate_tasks ~/.cache/halo-scout/train.jsonl [--repos-dir DIR] [--drop-invalid]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter

from scout import repos as R
from scout.data.common import REPOS_DIR, read_jsonl, write_jsonl
from scout.patch import diff_header_paths, patch_lines

_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+")


def removed_lines(patch: str) -> dict:
    """{path: {old line number: text}} for '-' lines."""
    out, cur, old = {}, None, 0
    for line in patch_lines(patch):
        if line.startswith("diff --git "):
            cur = (diff_header_paths(line) or (None, None))[0]
            if cur is not None:
                out.setdefault(cur, {})
            old = None
            continue
        m = _HUNK.match(line)
        if m and cur:
            old = int(m.group(1)) + (1 if m.group(2) == "0" else 0)
            continue
        if old is None or cur is None:
            continue
        if line.startswith("-"):
            out[cur][old] = line[1:]
            old += 1
        elif line.startswith("+") or line.startswith("\\"):
            pass
        else:
            old += 1
    return out


def validate(task: dict, repos_dir) -> list:
    errs = []
    bare = R.bare_path(repos_dir, task["repo"])
    if not R.has_commit(bare, task["base_commit"]):
        return ["base commit missing"]
    rem = removed_lines(task["patch"])
    for g in task["gold"]:
        try:
            text = R.read_blob(bare, task["base_commit"], g["path"])
        except RuntimeError:
            errs.append(f"{g['path']}: missing at base")
            continue
        lines = text.split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        n = len(lines)
        for a, b in g["ranges"]:
            if not 1 <= a <= b <= max(n, 1):
                errs.append(f"{g['path']}: range {a}-{b} outside 1-{n}")
        for num, t in rem.get(g["path"], {}).items():
            if num > n or lines[num - 1].rstrip("\r") != t.rstrip("\r"):
                errs.append(f"{g['path']}:{num} patch text does not match base")
                break
    return errs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tasks")
    ap.add_argument("--repos-dir", default=str(REPOS_DIR))
    ap.add_argument("--drop-invalid", action="store_true", help="rewrite the file without invalid tasks")
    a = ap.parse_args(argv)
    tasks = read_jsonl(a.tasks)
    bad = {}
    for t in tasks:
        e = validate(t, a.repos_dir)
        if e:
            bad[t["id"]] = e
    if a.drop_invalid and bad:
        tasks = [t for t in tasks if t["id"] not in bad]
        write_jsonl(a.tasks, tasks)
    ngold = Counter(min(len(t["gold"]), 6) for t in tasks)
    summary = {
        "tasks": len(tasks),
        "invalid": len(bad),
        "dropped": len(bad) if a.drop_invalid else 0,
        "repos": len({t["repo"] for t in tasks}),
        "orgs": len({t["repo"].split("/")[0].lower() for t in tasks}),
        "multi_file_share": round(sum(len(t["gold"]) > 1 for t in tasks) / max(len(tasks), 1), 3),
        "by_language": dict(Counter(t["language"] for t in tasks).most_common()),
        "by_gold_files": {str(k): ngold[k] for k in sorted(ngold)},
        "licenses": dict(Counter(t.get("license") for t in tasks).most_common(12)),
        "examples_invalid": dict(list(bad.items())[:10]),
    }
    print(json.dumps(summary, indent=1))
    sys.exit(1 if bad and not a.drop_invalid else 0)


if __name__ == "__main__":
    main()
