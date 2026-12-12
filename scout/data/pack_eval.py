"""Pack the tree of every eval task at its base commit, for reruns without GitHub or our clones.

  python -m scout.data.pack_eval --tasks ~/.cache/halo-scout/eval.jsonl \\
      --out ~/.cache/halo-scout/eval_pack --workers 2

Writes, under --out:
  trees/<task_id>.tar.gz  full tree (everything git tracks, export-ignore included), reproducible:
                          the same tree always gives the same bytes and sha256
  manifest.jsonl          task_id, repo, base_commit, license, file, bytes, sha256 and counts
  eval.jsonl              copy of the task file, so the pack is self-contained
  report.json             sizes and licenses (also printed as Markdown tables)

Existing archives whose size and sha256 match the manifest are kept. Files over 1 MB are
packed as they are (see scout/README.md for why they are not replaced by empty markers).
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scout import repos as R
from scout import trees as T
from scout.data.common import DATA_DIR, REPOS_DIR

# What redistributing the source code of a repo under this licence asks for. Informative only.
LICENSE_TERMS = {
    "MIT": ("permissive", "keep the copyright and licence notice"),
    "Apache-2.0": ("permissive", "keep the licence, notices and NOTICE file; mark changed files"),
    "BSD-3-Clause": ("permissive", "keep the copyright and licence notice"),
    "BSD-2-Clause": ("permissive", "keep the copyright and licence notice"),
    "Unlicense": ("public domain", "none"),
    "MPL-2.0": ("weak copyleft (file)", "keep MPL files under MPL with their notices; say where the source is"),
    "LGPL-2.1": ("weak copyleft", "keep the licence and notices; the source stays under LGPL"),
    "LGPL-3.0": ("weak copyleft", "keep the licence and notices; the source stays under LGPL"),
    "GPL-2.0": ("copyleft", "keep the licence and notices; redistribute only under GPL-2.0 with the full source"),
    "GPL-3.0": ("copyleft", "keep the licence and notices; redistribute only under GPL-3.0 with the full source"),
    "AGPL-3.0": ("strong copyleft", "as GPL-3.0; network use of modified code also obliges to offer the source"),
}
NO_LICENSE = ("none", "no licence: all rights reserved, redistribution is not granted")


def license_terms(spdx: str | None) -> tuple:
    if not spdx or spdx in ("NOASSERTION", "other", "custom-check-github"):
        return NO_LICENSE
    return LICENSE_TERMS.get(spdx, ("unknown", "check the licence text"))


def root_license_files(bare, sha: str) -> list:
    names = R._git(bare, "ls-tree", "--name-only", sha).splitlines()
    return sorted(n for n in names if n.upper().startswith(("LICENSE", "LICENCE", "COPYING", "NOTICE")))


def pack_task(task: dict, repos_dir: Path, out: Path, old: dict | None) -> dict:
    name = T.archive_name(task["id"])
    path = out / name
    bare = R.bare_path(repos_dir, task["repo"])
    if not R.has_commit(bare, task["base_commit"]):
        raise RuntimeError(f"{task['id']}: base commit missing from the local clone")
    if (
        old
        and old.get("base_commit") == task["base_commit"]
        and old.get("format") == T.PACK_FORMAT
        and path.exists()
        and path.stat().st_size == old["bytes"]
        and T.sha256_file(path) == old["sha256"]
    ):
        return old
    stats = T.pack_tree(bare, task["base_commit"], path)
    return {
        "task_id": task["id"],
        "repo": task["repo"],
        "base_commit": task["base_commit"],
        "license": task.get("license"),
        "license_files": root_license_files(bare, task["base_commit"]),
        "format": T.PACK_FORMAT,
        "file": name,
        "bytes": path.stat().st_size,
        "sha256": T.sha256_file(path),
        **stats,
    }


def size_report(entries: list) -> dict:
    sizes = sorted(e["bytes"] for e in entries)
    by_repo = defaultdict(int)
    for e in entries:
        by_repo[e["repo"]] += e["bytes"]
    top = sorted(entries, key=lambda e: -e["bytes"])[:10]
    return {
        "n_tasks": len(entries),
        "total_bytes": sum(sizes),
        "median_bytes": statistics.median(sizes),
        "max_bytes": sizes[-1],
        "raw_bytes": sum(e["raw_bytes"] for e in entries),
        "n_files": sum(e["n_files"] for e in entries),
        "big_files": sum(e["big_files"] for e in entries),
        "big_raw_bytes": sum(e["big_raw_bytes"] for e in entries),
        "big_gz_bytes": sum(e["big_gz_bytes"] for e in entries),
        "largest": [
            {k: e[k] for k in ("task_id", "repo", "bytes", "raw_bytes", "n_files", "big_files", "big_gz_bytes")}
            for e in top
        ],
        "largest_repos": sorted(by_repo.items(), key=lambda kv: -kv[1])[:10],
    }


def license_report(entries: list) -> list:
    repos = {}
    for e in entries:
        r = repos.setdefault(
            e["repo"], {"repo": e["repo"], "license": e["license"], "tasks": 0, "license_files": e["license_files"]}
        )
        r["tasks"] += 1
    rows = []
    for r in sorted(repos.values(), key=lambda r: (r["license"] or "", r["repo"])):
        kind, duty = license_terms(r["license"])
        rows.append({**r, "kind": kind, "redistribution": duty})
    return rows


def _mb(n) -> str:
    return f"{n / 1e6:,.1f} MB"


def print_report(rep: dict, lic: list, file=None) -> None:
    file = file or sys.stdout
    s = rep
    print("| | |\n|---|---|", file=file)
    print(f"| tasks | {s['n_tasks']} |", file=file)
    print(f"| total compressed | {_mb(s['total_bytes'])} |", file=file)
    print(f"| total uncompressed | {_mb(s['raw_bytes'])} |", file=file)
    print(f"| median per task | {_mb(s['median_bytes'])} |", file=file)
    print(f"| largest task | {_mb(s['max_bytes'])} |", file=file)
    print(
        f"| files over 1 MB | {s['big_files']} ({_mb(s['big_raw_bytes'])} uncompressed, "
        f"~{_mb(s['big_gz_bytes'])} compressed) |",
        file=file,
    )
    print("\n| task | compressed | uncompressed | files | >1 MB |\n|---|---|---|---|---|", file=file)
    for e in s["largest"]:
        print(
            f"| {e['task_id']} | {_mb(e['bytes'])} | {_mb(e['raw_bytes'])} | {e['n_files']} | "
            f"{e['big_files']} (~{_mb(e['big_gz_bytes'])}) |",
            file=file,
        )
    counts = Counter(r["license"] for r in lic)
    tasks = Counter()
    for r in lic:
        tasks[r["license"]] += r["tasks"]
    print("\n| licence | repos | tasks | kind | redistributing the code |\n|---|---|---|---|---|", file=file)
    for spdx, n in counts.most_common():
        kind, duty = license_terms(spdx)
        print(f"| {spdx} | {n} | {tasks[spdx]} | {kind} | {duty} |", file=file)
    missing = [r["repo"] for r in lic if not r["license_files"]]
    print(f"\nrepos without a LICENSE or COPYING file at the root of the tree: {len(missing)} {missing}", file=file)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", type=Path, default=DATA_DIR / "eval.jsonl")
    ap.add_argument("--repos-dir", type=Path, default=REPOS_DIR)
    ap.add_argument("--out", type=Path, default=DATA_DIR / "eval_pack")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, help="pack only the first N tasks (tests)")
    args = ap.parse_args(argv)

    tasks = [json.loads(l) for l in args.tasks.read_text().splitlines() if l.strip()]
    if args.limit:
        tasks = tasks[: args.limit]
    out = args.out
    (out / T.TREES_DIR).mkdir(parents=True, exist_ok=True)
    man_path = out / T.MANIFEST
    old = T.read_manifest(man_path) if man_path.exists() else {}

    def job(t):
        e = pack_task(t, args.repos_dir, out, old.get(t["id"]))
        print(f"{t['id']} {_mb(e['bytes'])}", file=sys.stderr, flush=True)
        return e

    with ThreadPoolExecutor(args.workers) as ex:
        entries = list(ex.map(job, tasks))
    entries.sort(key=lambda e: e["task_id"])
    if not args.limit:  # archives of tasks no longer in the task file
        keep = {e["file"] for e in entries}
        for p in (out / T.TREES_DIR).glob("*.tar.gz"):
            if f"{T.TREES_DIR}/{p.name}" not in keep:
                p.unlink()
    tmp = man_path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(e, sort_keys=True) + "\n" for e in entries))
    tmp.replace(man_path)
    if args.tasks.resolve() != (out / "eval.jsonl").resolve():
        shutil.copyfile(args.tasks, out / "eval.jsonl")
    rep, lic = size_report(entries), license_report(entries)
    (out / "report.json").write_text(json.dumps({"sizes": rep, "licenses": lic}, indent=1))
    print_report(rep, lic)


if __name__ == "__main__":
    main()
