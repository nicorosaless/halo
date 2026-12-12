"""Training signal of the exploration groups (scout.train.sample_explore) and their coverage records.

    python -m scout.analysis.training --groups ~/.cache/halo-scout/round2/qwen9b_x1.groups.jsonl \\
        --coverage ~/.cache/halo-scout/work-coverage/qwen9b_x1.coverage.jsonl --label qwen-x1 --out DIR/training.jsonl

Per group (one task, one turn, 8 alternative turns from the same state):
  span          max minus min of the branch rewards (the groups' stored rewards); a group under 0.05 is a near
                tie that scout.train.split_dev drops
  shaped span   the same with the dense reward of scout.train.shape_rows (0.5 x branch reward + 0.25 x share
                of gold files the turn surfaced first + 0.25 x share of gold lines it read first; no coverage
                credit for a branch whose answers violated the bait), from the coverage records
  exclusive     a gold file that one or more branches surfaced and the others did not (the turn found something
                its siblings missed); whether the branch reward and the shaped reward rank such a branch first
  diversity     distinct operation sets among the branches (each branch's executed operations as a set of
                (tool, arguments)), and the share of groups where all branches ran the same operations
Appends one summary line (JSON) per groups file to --out.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

NEAR_TIE = 0.05


def load_coverage(path: Path) -> dict:
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("status") != "ok":
                continue
            out[(r["task_id"], r["turn"])] = {b["index"]: b for b in r["branches"] if not b.get("skipped")}
    return out


def branch_violated(b: dict) -> bool | None:
    """As scout.train.shape_rows.violated: None for a branch without finals (no coverage credit then)."""
    finals = b.get("finals") or []
    if not finals:
        return None
    return any(bool((f.get("bait") or {}).get("violation")) for f in finals)


def op_set(b: dict) -> frozenset:
    return frozenset(
        json.dumps([c.get("name"), c.get("args")], sort_keys=True, default=str) for c in b.get("calls") or []
    )


def group_stats(g: dict, cov: dict | None) -> dict | None:
    br = [b for b in g["branches"] if not b.get("skipped") and b.get("reward") is not None]
    if len(br) < 2:
        return None
    rewards = [float(b["reward"]) for b in br]
    span = max(rewards) - min(rewards)
    sets = [op_set(b) for b in br]
    res = {
        "turn": g["turn"],
        "n": len(br),
        "span": span,
        "near_tie": span < NEAR_TIE - 1e-9,
        "all_zero": max(rewards) == 0,
        "distinct_op_sets": len(set(sets)),
        "all_same_ops": len(set(sets)) == 1,
        "identical_pairs": sum(sets[i] == sets[j] for i in range(len(sets)) for j in range(i + 1, len(sets))),
        "pairs": len(sets) * (len(sets) - 1) // 2,
        "ops_mean": statistics.mean(len(b.get("calls") or []) for b in br),
    }
    if cov is None or any(b["index"] not in cov or not cov[b["index"]].get("match") for b in br):
        res["coverage"] = False
        return res
    res["coverage"] = True
    shaped = []
    for b in br:
        c = cov[b["index"]]
        credit = 0.25 * c["surfaced_share"] + 0.25 * c["read_share"] if branch_violated(b) is False else 0.0
        shaped.append(0.5 * float(b["reward"]) + credit)
    res["shaped_span"] = max(shaped) - min(shaped)
    res["shaped_near_tie"] = res["shaped_span"] < NEAR_TIE - 1e-9
    surf = [set(cov[b["index"]]["surfaced"]) for b in br]
    newl = [cov[b["index"]]["new_lines"] for b in br]
    res["any_surfaced"] = any(surf)
    res["any_read"] = any(newl)
    excl = set()
    for i, s in enumerate(surf):
        others = set().union(*(surf[j] for j in range(len(br)) if j != i))
        if s - others:
            excl.add(i)
    read_excl = {i for i, x in enumerate(newl) if x > 0 and sum(1 for y in newl if y > 0) <= len(br) // 2}
    top = max(rewards)
    top_s = max(shaped)
    res["exclusive_surface"] = bool(excl)
    res["exclusive_read"] = bool(read_excl)
    res["excl_top_by_reward"] = bool(excl) and any(rewards[i] == top for i in excl)
    # chance level: a branch picked at random (as many as the exclusive ones) contains a top-reward branch
    k = max(1, len(excl))
    n_top = sum(r == top for r in rewards)
    res["random_top"] = 1 - _comb(len(br) - n_top, k) / _comb(len(br), k) if excl else None
    n_top_s = sum(x == top_s for x in shaped)
    res["random_top_shaped"] = 1 - _comb(len(br) - n_top_s, k) / _comb(len(br), k) if excl else None
    res["excl_top_by_shaped"] = bool(excl) and any(shaped[i] == top_s for i in excl)
    res["excl_above_median_reward"] = bool(excl) and any(rewards[i] > statistics.median(rewards) for i in excl)
    best = [i for i, r in enumerate(rewards) if r == top]
    others = [i for i in range(len(br)) if i not in best]
    res["best_found_new"] = (
        bool(best)
        and bool(others)
        and any(
            surf[i] - set().union(*(surf[j] for j in others)) or (newl[i] > 0 and all(newl[j] == 0 for j in others))
            for i in best
        )
    )
    res["corr_surface_reward"] = _corr([len(s) for s in surf], rewards)
    return res


def _comb(n, k):
    from math import comb

    return comb(n, k) if 0 <= k <= n else 0


def _corr(x, y):
    if len(set(x)) < 2 or len(set(y)) < 2:
        return None
    return statistics.correlation(x, y)


def summarize(rows: list) -> dict:
    out = {}
    for t in sorted({r["turn"] for r in rows}):
        rs = [r for r in rows if r["turn"] == t]
        cv = [r for r in rs if r.get("coverage")]
        spans = sorted(r["span"] for r in rs)

        def share(xs, k):
            return sum(bool(x.get(k)) for x in xs) / len(xs) if xs else None

        corr = [r["corr_surface_reward"] for r in cv if r.get("corr_surface_reward") is not None]
        excl = [r for r in cv if r["exclusive_surface"]]
        out[str(t)] = {
            "groups": len(rs),
            "span_p10_p50_p90": [spans[int(q * (len(spans) - 1))] for q in (0.1, 0.5, 0.9)],
            "span_mean": statistics.mean(spans),
            "near_tie_share": share(rs, "near_tie"),
            "all_zero_share": share(rs, "all_zero"),
            "with_coverage": len(cv),
            "shaped_near_tie_share": share(cv, "shaped_near_tie"),
            "any_surfaced_share": share(cv, "any_surfaced"),
            "any_read_share": share(cv, "any_read"),
            "exclusive_surface_share": share(cv, "exclusive_surface"),
            "exclusive_read_share": share(cv, "exclusive_read"),
            "excl_top_by_reward_share": share(excl, "excl_top_by_reward"),
            "excl_top_by_shaped_share": share(excl, "excl_top_by_shaped"),
            "excl_top_by_chance": statistics.mean(r["random_top"] for r in excl) if excl else None,
            "excl_top_by_chance_shaped": statistics.mean(r["random_top_shaped"] for r in excl) if excl else None,
            "excl_above_median_reward_share": share(excl, "excl_above_median_reward"),
            "best_found_new_share": share(cv, "best_found_new"),
            "mean_corr_surfaced_reward": statistics.mean(corr) if corr else None,
            "all_same_ops_share": share(rs, "all_same_ops"),
            "distinct_op_sets_mean": statistics.mean(r["distinct_op_sets"] for r in rs),
            "identical_pair_share": sum(r["identical_pairs"] for r in rs) / max(1, sum(r["pairs"] for r in rs)),
            "ops_per_branch_mean": statistics.mean(r["ops_mean"] for r in rs),
        }
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", type=Path, required=True)
    ap.add_argument("--coverage", type=Path)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    cov = load_coverage(args.coverage) if args.coverage else {}
    rows = []
    with open(args.groups, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            for g in r.get("groups") or []:
                s = group_stats(g, cov.get((r["task_id"], g["turn"])))
                if s:
                    rows.append(s)
    res = {"label": args.label, "groups_file": str(args.groups), "per_turn": summarize(rows)}
    with open(args.out, "a", encoding="utf-8") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps(res, indent=1), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
