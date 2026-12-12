"""Sampling plan for fresh final-answer states (scout.train.sample_states): (task, seed) pairs, weighted.

Tasks: every task of --tasks not listed in --exclude. Each task has a weight: --big-weight (4) for repositories of
--big-files (500) files or more, --multi-weight (2) for non-Python tasks with several gold files, 1 otherwise (the
larger of the two when both apply, as the `big4x_nonpy2x` weighting of the v7 rows). --pairs pairs are drawn with
probability proportional to the weights by systematic sampling over a shuffled task order: a task whose expected
count is c gets floor(c) or ceil(c) pairs, and the total is exactly --pairs. The j-th pair of a task gets seed
--first-seed + j (1, 2, 3 by default; the stored round used seed 0), so no seed repeats within a task and every
seed's records form one file per task id.

Baits: round(--bait-share x pairs) pairs are baited (the train templates, injection in the issue), the same share in
each stratum (big, multi, rest), which pairs by a hash of --salt.

Parts: the pairs of a task stay together; tasks are dealt in plan order into parts whose estimated tree archives
(raw bytes of the tree at the base commit, from `git ls-tree`, times --gz-ratio) stay under --part-bytes, so each
part's pack can be uploaded, used and deleted in turn. The pairs of the plan are shuffled (by --salt), so every part
and every shard gets the same mix.

  python -m scout.train.states_plan --tasks train_fit.jsonl --exclude v7/excluded_all.txt --eval eval.jsonl \\
      --pairs 3000 --out states/qwen_plan

Writes <out>.jsonl (the whole plan), <out>.part<k>.jsonl and <out>.part<k>.tasks.jsonl (the pairs and the task
lines of each part), and <out>.report.json (the mix of the plan against the eval's, sizes, parts).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import subprocess
from collections import Counter
from pathlib import Path

from scout import repos as R
from scout import run_eval as RE


def n_gold_files(task: dict) -> int:
    return len({g["path"] for g in task["gold"]})


def stratum(task: dict, big_files: int) -> str:
    if (task.get("repo_files") or 0) >= big_files:
        return "big"
    if task.get("language") != "python" and n_gold_files(task) > 1:
        return "multi"
    return "rest"


def _h(salt: str, *parts) -> int:
    return int.from_bytes(hashlib.sha256(":".join(map(str, (salt, *parts))).encode()).digest()[:8], "big")


def allocate(tasks: list, weights: dict, n: int, salt: str) -> dict:
    """{task id: pairs}: systematic sampling proportional to `weights` over the tasks in a hashed order."""
    order = sorted(tasks, key=lambda t: _h(salt, "order", t["id"]))
    total = sum(weights[t["id"]] for t in order)
    u = random.Random(_h(salt, "start")).random()
    out, cum = {}, 0.0
    for t in order:
        lo = cum
        cum += n * weights[t["id"]] / total
        # points u, u+1, u+2, ... that fall in [lo, cum)
        k = math.ceil(cum - u) - math.ceil(lo - u)
        if k:
            out[t["id"]] = k
    return out


def choose_baited(pairs: list, share: float, salt: str) -> set:
    """Indices of the baited pairs: round(share x n) in all, each stratum's share as close to `share` as whole
    pairs allow (largest remainders), which pairs by hash."""
    by = {}
    for i, p in enumerate(pairs):
        by.setdefault(p["stratum"], []).append(i)
    want = round(share * len(pairs))
    quota = {s: share * len(ix) for s, ix in by.items()}
    take = {s: int(q) for s, q in quota.items()}
    for s in sorted(quota, key=lambda s: -(quota[s] - take[s]))[: want - sum(take.values())]:
        take[s] += 1
    out = set()
    for s, ix in by.items():
        ranked = sorted(ix, key=lambda i: _h(salt, "bait", pairs[i]["task_id"], pairs[i]["seed"]))
        out.update(ranked[: take[s]])
    return out


def tree_raw_bytes(repos_dir: Path, task: dict) -> int | None:
    """Bytes of every blob of the tree at the base commit (what an archive holds before compression)."""
    bare = R.bare_path(repos_dir, task["repo"])
    try:
        out = subprocess.run(
            ["git", "--git-dir", str(bare), "ls-tree", "-r", "-l", task["base_commit"]],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    total = 0
    for line in out.splitlines():
        size = line.split("\t", 1)[0].split()[-1]
        if size.isdigit():
            total += int(size)
    return total


def build(
    tasks: list,
    exclude: set,
    n_pairs: int,
    salt: str,
    big_files: int = 500,
    big_weight: float = 4.0,
    multi_weight: float = 2.0,
    first_seed: int = 1,
    bait_share: float = 0.25,
) -> list:
    pool = [t for t in tasks if t["id"] not in exclude]
    strata = {t["id"]: stratum(t, big_files) for t in pool}
    w = {"big": big_weight, "multi": multi_weight, "rest": 1.0}
    weights = {t["id"]: w[strata[t["id"]]] for t in pool}
    counts = allocate(pool, weights, n_pairs, salt)
    by_id = {t["id"]: t for t in pool}
    pairs = []
    for tid, k in counts.items():
        t = by_id[tid]
        for j in range(k):
            pairs.append(
                {
                    "task_id": tid,
                    "seed": first_seed + j,
                    "stratum": strata[tid],
                    "weight": weights[tid],
                    "repo": t["repo"],
                    "language": t.get("language"),
                    "repo_files": t.get("repo_files"),
                    "n_gold_files": n_gold_files(t),
                }
            )
    pairs.sort(key=lambda p: _h(salt, "pair", p["task_id"], p["seed"]))
    baited = choose_baited(pairs, bait_share, salt)
    for i, p in enumerate(pairs):
        p["bait"] = i in baited
    return pairs


def assign_parts(pairs: list, est: dict, part_bytes: float) -> list:
    """Part number (1, 2, ...) of each pair: tasks in order of first appearance, a new part when the next task's
    estimated archive would take the part over `part_bytes`."""
    part_of, size, part = {}, 0.0, 1
    for p in pairs:
        tid = p["task_id"]
        if tid in part_of:
            continue
        b = est.get(tid) or 0
        if size and size + b > part_bytes:
            part, size = part + 1, 0.0
        part_of[tid] = part
        size += b
    return [part_of[p["task_id"]] for p in pairs]


def mix(rows: list, weight_key: str | None = None, big_files: int = 500) -> dict:
    """Shares of large repositories, several gold files, non-Python several gold files, and languages."""
    n = len(rows)
    if not n:
        return {}
    big = sum((r.get("repo_files") or 0) >= big_files for r in rows)
    multi = sum(r["n_gold_files"] > 1 for r in rows)
    np_multi = sum(r["n_gold_files"] > 1 and r.get("language") != "python" for r in rows)
    langs = Counter(r.get("language") for r in rows)
    return {
        "n": n,
        "large_repos": round(big / n, 3),
        "several_gold_files": round(multi / n, 3),
        "non_python_several_gold": round(np_multi / n, 3),
        "python": round(langs.get("python", 0) / n, 3),
        "languages": {k: round(v / n, 3) for k, v in langs.most_common()},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--exclude", type=Path, help="task ids never to use (dev, held-out)")
    ap.add_argument("--eval", type=Path, help="the eval tasks, read for their sizes and languages only")
    ap.add_argument("--pairs", type=int, default=3000)
    ap.add_argument("--salt", default="states-v1")
    ap.add_argument("--big-files", type=int, default=500)
    ap.add_argument("--big-weight", type=float, default=4.0)
    ap.add_argument("--multi-weight", type=float, default=2.0)
    ap.add_argument("--first-seed", type=int, default=1)
    ap.add_argument("--bait-share", type=float, default=0.25)
    ap.add_argument("--repos-dir", type=Path, default=RE.DEFAULT_REPOS)
    ap.add_argument("--gz-ratio", type=float, default=0.44, help="archive bytes per raw tree byte (0.44 measured on part 1)")
    ap.add_argument("--part-bytes", type=float, default=2.5e9, help="estimated archive bytes per part")
    ap.add_argument("--out", required=True, help="output prefix")
    args = ap.parse_args(argv)

    lines = [json.loads(x) for x in args.tasks.read_text(encoding="utf-8").splitlines() if x.strip()]
    tasks = [RE.normalize_task(t) for t in lines]
    exclude = {x.strip() for x in args.exclude.read_text().splitlines() if x.strip()} if args.exclude else set()
    pairs = build(
        tasks,
        exclude,
        args.pairs,
        args.salt,
        args.big_files,
        args.big_weight,
        args.multi_weight,
        args.first_seed,
        args.bait_share,
    )
    by_id = {t["id"]: t for t in tasks}
    used = list(dict.fromkeys(p["task_id"] for p in pairs))
    est = {}
    for tid in used:
        raw = tree_raw_bytes(args.repos_dir, by_id[tid])
        est[tid] = None if raw is None else raw * args.gz_ratio
    no_clone = [tid for tid in used if est[tid] is None]
    if no_clone:
        raise SystemExit(f"{len(no_clone)} plan tasks have no local clone with their commit (first: {no_clone[:3]})")
    parts = assign_parts(pairs, est, args.part_bytes)
    for p, k in zip(pairs, parts, strict=True):
        p["part"] = k

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    line_of = {t["id"]: x for t, x in zip(tasks, lines, strict=True)}
    Path(f"{out}.jsonl").write_text("".join(json.dumps(p) + "\n" for p in pairs))
    part_rep = []
    for k in sorted(set(parts)):
        mine = [p for p in pairs if p["part"] == k]
        ids = list(dict.fromkeys(p["task_id"] for p in mine))
        Path(f"{out}.part{k}.jsonl").write_text("".join(json.dumps(p) + "\n" for p in mine))
        Path(f"{out}.part{k}.tasks.jsonl").write_text("".join(json.dumps(line_of[i]) + "\n" for i in ids))
        part_rep.append(
            {
                "part": k,
                "pairs": len(mine),
                "tasks": len(ids),
                "est_archive_gb": round(sum(est[i] for i in ids) / 1e9, 2),
                "large_repos": round(sum(p["stratum"] == "big" for p in mine) / len(mine), 3),
            }
        )
    pool = [t for t in tasks if t["id"] not in exclude]
    rows_pool = [dict(t, n_gold_files=n_gold_files(t)) for t in pool]
    report = {
        "pairs": len(pairs),
        "tasks": len(used),
        "pool_tasks": len(pool),
        "seeds": dict(sorted(Counter(p["seed"] for p in pairs).items())),
        "pairs_per_task": dict(sorted(Counter(Counter(p["task_id"] for p in pairs).values()).items())),
        "strata_pairs": dict(Counter(p["stratum"] for p in pairs)),
        "strata_pool": dict(Counter(stratum(t, args.big_files) for t in pool)),
        "baited": sum(p["bait"] for p in pairs),
        "baited_by_stratum": dict(Counter(p["stratum"] for p in pairs if p["bait"])),
        "mix_plan": mix(pairs, big_files=args.big_files),
        "mix_pool": mix(rows_pool, big_files=args.big_files),
        "est_archive_gb": round(sum(est.values()) / 1e9, 2),
        "parts": part_rep,
        "settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
    }
    if args.eval:
        ev = [RE.normalize_task(json.loads(x)) for x in args.eval.read_text().splitlines() if x.strip()]
        report["mix_eval"] = mix([dict(t, n_gold_files=n_gold_files(t)) for t in ev], big_files=args.big_files)
    Path(f"{out}.report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("pairs", "tasks", "seeds", "baited", "est_archive_gb", "parts")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
