"""Delete bare clones that no task file references (e.g. repos rejected for size).

python -m scout.data.prune_repos train.jsonl eval.jsonl [--dry-run]
"""

from __future__ import annotations

import argparse
import shutil
import sys

from scout import repos as R
from scout.data.common import REPOS_DIR, read_jsonl


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task_files", nargs="+")
    ap.add_argument("--repos-dir", default=str(REPOS_DIR))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    keep = set()
    for f in a.task_files:
        keep |= {R.bare_path(a.repos_dir, t["repo"]).name for t in read_jsonl(f)}
    removed = 0
    for p in sorted(R.Path(a.repos_dir).glob("*.git")):
        if p.name in keep:
            continue
        removed += 1
        if not a.dry_run:
            shutil.rmtree(p, ignore_errors=True)
            lock = p.with_name(p.name + ".lock")
            if lock.exists():
                lock.unlink()
    print(f"kept {len(keep)} repos, {'would remove' if a.dry_run else 'removed'} {removed}", file=sys.stderr)


if __name__ == "__main__":
    main()
