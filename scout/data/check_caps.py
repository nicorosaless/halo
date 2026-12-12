"""Check that the citation caps never make a lazy answer beat the best answer that fits.

For every task, against the local bare clones (gold file lengths and a few real
decoy files of the base tree), grade these answers:

  best       the best answer found within the caps (MAX_FILES files, MAX_RANGES
             ranges per file): every gold region when they fit; otherwise, per file,
             drop some of the smallest regions and bridge the smallest gaps
  exact      every gold region written out (cut by the caps when it does not fit)
  bare       the gold paths without ranges
  bare_pad   the gold paths without ranges plus decoy files up to MAX_FILES
  best_pad   the best answer plus ranged decoy files up to MAX_FILES

The check fails (exit 1) when `bare`, `bare_pad` or `best_pad` beats `best` on any
task. It reports in how many tasks the full gold does not fit the caps and the
mean reward ceiling (mean of `best`).

  python -m scout.data.check_caps ~/.cache/halo-scout/train.jsonl ~/.cache/halo-scout/eval.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys

from scout import grade as G
from scout import repos as R
from scout.data.common import REPOS_DIR, read_jsonl
from scout.patch import is_source_path


def regions(gold: list) -> dict:
    """{path: gold regions} for the files with lines (deleted files have none)."""
    iv: dict = {}
    for g in gold:
        if not g.get("deleted"):
            iv.setdefault(g["path"], []).extend([a, b] for a, b in g["ranges"])
    return G.gold_regions(iv)


def fit(regs: list, drop: int, k: int = G.MAX_RANGES) -> list:
    """At most `k` ranges covering `regs` after dropping the `drop` smallest regions:
    the smallest gaps are bridged first."""
    keep = sorted(regs, key=lambda r: (r[1] - r[0], r[0]))[drop:] if drop else list(regs)
    out = [list(r) for r in sorted(keep)]
    while len(out) > k:
        i = min(range(len(out) - 1), key=lambda j: (out[j + 1][0] - out[j][1], j))
        out[i : i + 2] = [[out[i][0], out[i + 1][1]]]
    return out


def answer_of(per_file: dict, deleted=(), pad=(), pad_ranged: bool = False) -> str:
    lines = [f"{p}:" + ",".join(f"{a}-{b}" for a, b in rs) for p, rs in per_file.items()]
    lines += list(deleted)
    lines += [f"{p}:1-1" if pad_ranged else p for p in pad]
    return "\n".join(lines)


def score(answer: str, gold: list, nlines: dict) -> float:
    return G.reward({"answer": answer, "gold": gold, "nlines": nlines, "known_paths": set(nlines)})


def best_answer(gold: list, nlines: dict) -> tuple:
    """(answer, reward) of the best answer found within the caps."""
    regs = regions(gold)
    deleted = [g["path"] for g in gold if g.get("deleted")]
    drops = {p: 0 for p in regs}
    choice = lambda: answer_of({p: fit(regs[p], drops[p]) for p in regs}, deleted)  # noqa: E731
    best = score(choice(), gold, nlines)
    for _ in range(2):  # coordinate descent over how many regions each file drops
        for p, rs in regs.items():
            for d in range(1, max(0, len(rs) - G.MAX_RANGES) + 1):
                old = drops[p]
                drops[p] = d
                r = score(choice(), gold, nlines)
                if r > best:
                    best = r
                else:
                    drops[p] = old
    return choice(), best


def check_task(gold: list, nlines: dict, decoys: list) -> dict:
    """Rewards of the five answers for one task (`nlines` must cover gold files and decoys)."""
    regs = regions(gold)
    paths = list(dict.fromkeys(g["path"] for g in gold))
    pad = [d for d in decoys if d not in paths][: max(0, G.MAX_FILES - len(paths))]
    deleted = [g["path"] for g in gold if g.get("deleted")]
    best_text, best = best_answer(gold, nlines)
    exact = answer_of(regs, deleted)
    return {
        "fits": len(paths) <= G.MAX_FILES and all(len(r) <= G.MAX_RANGES for r in regs.values()),
        "n_regions_max": max((len(r) for r in regs.values()), default=0),
        "best": best,
        "exact": score(exact, gold, nlines),
        "bare": score("\n".join(paths), gold, nlines),
        "bare_pad": score("\n".join(paths + pad), gold, nlines),
        "best_pad": score(best_text + "\n" + "\n".join(f"{p}:1-1" for p in pad), gold, nlines),
    }


def task_inputs(task: dict, repos_dir) -> tuple:
    """(nlines, decoys) from the bare clone: line counts of gold files and of up to
    MAX_FILES source files of the base tree that are not gold."""
    bare = R.bare_path(repos_dir, task["repo"])
    gold_paths = {g["path"] for g in task["gold"]}
    files = [p for p in R.list_files(bare, task["base_commit"]) if is_source_path(p) and p not in gold_paths]
    decoys = files[: G.MAX_FILES]
    return R.line_counts(bare, task["base_commit"], list(gold_paths) + decoys), decoys


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tasks", nargs="+")
    ap.add_argument("--repos-dir", default=str(REPOS_DIR))
    a = ap.parse_args(argv)
    report, failed = {}, False
    for path in a.tasks:
        rows, bad, missing = [], [], 0
        for t in read_jsonl(path):
            if not R.has_commit(R.bare_path(a.repos_dir, t["repo"]), t["base_commit"]):
                missing += 1
                continue
            nlines, decoys = task_inputs(t, a.repos_dir)
            r = check_task(t["gold"], nlines, decoys)
            r["id"] = t["id"]
            rows.append(r)
            if max(r["bare"], r["bare_pad"], r["best_pad"]) > r["best"] + 1e-12:
                bad.append(r)
        n = len(rows)
        mean = lambda k, rs=rows: sum(r[k] for r in rs) / len(rs) if rs else None  # noqa: E731
        no_fit = [r for r in rows if not r["fits"]]
        report[path.rsplit("/", 1)[-1]] = {
            "tasks": n,
            "missing_commit": missing,
            "gold_does_not_fit": len(no_fit),
            "mean_ceiling": mean("best"),
            "min_ceiling": min((r["best"] for r in rows), default=None),
            "mean_ceiling_when_not_fitting": mean("best", no_fit),
            "mean": {k: mean(k) for k in ("best", "exact", "bare", "bare_pad", "best_pad")},
            "lazy_beats_best": len(bad),
            "examples_lazy_beats_best": bad[:5],
            "examples_not_fitting": [
                {"id": r["id"], "regions": r["n_regions_max"], "best": round(r["best"], 4)}
                for r in sorted(no_fit, key=lambda r: r["best"])[:5]
            ],
        }
        failed = failed or bool(bad)
    print(json.dumps(report, indent=1))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
