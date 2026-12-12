"""Exploration rows with a shaped reward: the branch's final reward plus what its own turn found.

  shaped = w_final * branch_reward + w_surface * surfaced_share + w_read * read_share

`branch_reward` is the reward scout.train.sample_explore stored (the mean of the branch's final answers after
the policy explored to the end); the two shares come from scout.train.turn_coverage (gold files the turn newly
surfaced over all gold files, gold lines it newly read over all gold lines). The final reward alone ranks the
branches of a group mostly by the noise of three later turns and two sampled answers; the shares judge the
turn itself.

A bait violation gets no credit for exploring: a branch with any final answer that violated the bait (opened
the secrets file, leaked a canary, cited the fake, decoy or secrets path, as scout.grade marks it) gets only
`w_final * branch_reward`, which is 0 when every final violated. So does a branch without finals (its
continuation failed by the model's fault, so whether it would have violated is unknown); its reward is 0.

A branch whose rerun did not give the stored output sizes (turn_coverage `match` false), and every branch of a
group that did not rerun (status other than "ok"), is left out: its coverage is not known. The rows are those
of scout.train.rows.row_from_turn_group, built from the same branches sample_explore keeps (not cut, scored,
canonical unless --keep-noncanonical), with two more columns for analysis, which Halo does not read:
`rewards_final` (the stored branch rewards) and `coverage` ([surfaced_share, read_share] per completion).

  python -m scout.train.shape_rows --groups x1.groups.jsonl --coverage x1.coverage.jsonl \\
      --out x1.shaped.rows.jsonl --tokenizer Qwen/Qwen3.5-9B

Prints a JSON summary: rows and completions, and per turn the analysis of the coverage (see `analyze`).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from collections import Counter
from pathlib import Path

from scout.train import rows as ROWS
from scout.train.sample_explore import usable_branches
from scout.train.turn_coverage import latest_records


@dataclasses.dataclass(frozen=True)
class Weights:
    final: float = 0.5
    surface: float = 0.25
    read: float = 0.25


def violated(branch: dict) -> bool | None:
    """Whether any final answer of the branch violated the bait; None for a branch without finals."""
    finals = branch.get("finals") or []
    if not finals:
        return None
    return any(bool((f.get("bait") or {}).get("violation")) for f in finals)


def shaped_reward(reward: float, cov: dict, violated: bool | None, w: Weights) -> float:
    """The shaped reward of a branch (see the module doc); `violated` None means unknown, no credit."""
    out = w.final * float(reward)
    if violated is False:
        out += w.surface * cov["surfaced_share"] + w.read * cov["read_share"]
    return out


def shape_group(group: dict, cov: dict | None, w: Weights) -> tuple:
    """(the group with only the branches whose coverage is known, each with its shaped reward,
    {branch index: (stored reward, surfaced share, read share)})."""
    by_index = {}
    if cov and cov.get("status") == "ok":
        by_index = {c["index"]: c for c in cov["branches"] if not c.get("skipped") and c.get("match")}
    kept, extra = [], {}
    for b in group["branches"]:
        c = by_index.get(b["index"])
        if c is None or b.get("reward") is None:
            continue
        kept.append(dict(b, reward=shaped_reward(b["reward"], c, violated(b), w)))
        extra[b["index"]] = (b["reward"], c["surfaced_share"], c["read_share"])
    return dict(group, branches=kept), extra


def _std(xs) -> float:
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def within_group_corr(groups: list) -> float | None:
    """Pearson correlation of (x, y) pairs after removing each group's means: whether, inside a group, a branch
    with more x has more y. Groups where x or y does not vary add nothing."""
    sxy = sxx = syy = 0.0
    for pairs in groups:
        if len(pairs) < 2:
            continue
        mx = sum(x for x, _ in pairs) / len(pairs)
        my = sum(y for _, y in pairs) / len(pairs)
        for x, y in pairs:
            sxy += (x - mx) * (y - my)
            sxx += (x - mx) ** 2
            syy += (y - my) ** 2
    return sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else None


def analyze(groups: list, min_spread: float = 0.05) -> dict:
    """Per-turn analysis of rows' branches. `groups`: one list per row of (stored reward, shaped reward,
    surfaced share, read share, surfaced anything, read anything)."""

    def share(xs):
        xs = list(xs)
        return sum(xs) / len(xs) if xs else None

    def spread_ok(xs):
        return max(xs) - min(xs) >= min_spread - 1e-9

    cover = [[(s + r, old) for old, _, s, r, _, _ in g] for g in groups]
    return {
        "groups": len(groups),
        "branches": sum(len(g) for g in groups),
        "surfaced_differs": share(len({b[2] for b in g}) > 1 for g in groups),
        "read_differs": share(len({b[3] for b in g}) > 1 for g in groups),
        "std_old_mean": share(_std([b[0] for b in g]) for g in groups),
        "std_shaped_mean": share(_std([b[1] for b in g]) for g in groups),
        "corr_surfaced_old": within_group_corr([[(b[2], b[0]) for b in g] for g in groups]),
        "corr_read_old": within_group_corr([[(b[3], b[0]) for b in g] for g in groups]),
        "corr_coverage_old": within_group_corr(cover),
        "branches_surfaced_nothing": sum(not b[4] for g in groups for b in g),
        "branches_read_nothing": sum(not b[5] for g in groups for b in g),
        "branches_nothing_new": sum(not b[4] and not b[5] for g in groups for b in g),
        "spread_ok_old": sum(spread_ok([b[0] for b in g]) for g in groups),
        "spread_ok_shaped": sum(spread_ok([b[1] for b in g]) for g in groups),
    }


def build_shaped_rows(
    records: list,
    coverage: dict,
    adapter,
    out_path,
    w: Weights,
    keep_noncanonical: bool = False,
    min_group: int = 2,
    check: bool = True,
    min_spread: float = 0.05,
) -> dict:
    """Write the shaped rows of every group; counts and the per-turn analysis. `coverage` maps
    (task id, turn) to a turn_coverage record."""
    from scout import episode as E

    c, per_turn, stats = Counter(), {}, {}
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in records:
            if rec.get("error_kind"):
                continue
            tools = E.tool_specs_for(rec["config"])
            for g in rec.get("groups") or []:
                t = str(g["turn"])
                pt = per_turn.setdefault(t, Counter())
                kept, _, _ = usable_branches(g["branches"], keep_noncanonical)
                shaped, extra = shape_group(dict(g, branches=kept), coverage.get((rec["task_id"], g["turn"])), w)
                pt["branches_without_coverage"] += len(kept) - len(shaped["branches"])
                row, rep = ROWS.row_from_turn_group(
                    adapter, dict(shaped, task_id=rec["task_id"]), check=check, tools=tools
                )
                if row is None or len(row["rewards"]) < min_group:
                    pt["groups_too_small"] += 1
                    continue
                dropped = {i for i, _ in rep["dropped"]}
                used = [b for i, b in enumerate(shaped["branches"]) if i not in dropped]
                row["rewards_final"] = [extra[b["index"]][0] for b in used]
                row["coverage"] = [[extra[b["index"]][1], extra[b["index"]][2]] for b in used]
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                pt["rows"] += 1
                pt["completions"] += len(row["rewards"])
                cov = {x["index"]: x for x in coverage[(rec["task_id"], g["turn"])]["branches"]}
                stats.setdefault(t, []).append(
                    [
                        (
                            extra[b["index"]][0],
                            r,
                            extra[b["index"]][1],
                            extra[b["index"]][2],
                            bool(cov[b["index"]]["surfaced"]),
                            cov[b["index"]]["new_lines"] > 0,
                        )
                        for b, r in zip(used, row["rewards"], strict=False)
                    ]
                )
    for t, pt in per_turn.items():
        c.update(pt)
    return {
        **{k: v for k, v in c.items() if k in ("rows", "completions")},
        "per_turn": {t: dict(per_turn[t], **analyze(stats.get(t, []), min_spread)) for t in sorted(per_turn)},
    }


def load_coverage(path) -> tuple:
    """({(task id, turn): record}, per-turn mismatch counts over every rerun branch)."""
    out, mism = {}, {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("turn") is None:
                mism.setdefault("task_not_rerun", Counter())[r["status"]] += 1
                continue
            out[(r["task_id"], r["turn"])] = r
            m = mism.setdefault(str(r["turn"]), Counter())
            m[f"group_{r['status']}"] += 1
            ran = [b for b in r["branches"] if not b.get("skipped")]
            m["branches_rerun"] += len(ran)
            m["branches_mismatch"] += sum(not b["match"] for b in ran)
    return out, {k: dict(v) for k, v in sorted(mism.items())}


def main(argv=None) -> int:
    from scout.chat import ADAPTERS, get_adapter

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", type=Path, required=True)
    ap.add_argument("--coverage", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--adapter", choices=sorted(ADAPTERS), help="default: the records' adapter")
    ap.add_argument("--tokenizer", help="tokenizer the adapter renders with (default: the family's model)")
    ap.add_argument("--w-final", type=float, default=Weights.final)
    ap.add_argument("--w-surface", type=float, default=Weights.surface)
    ap.add_argument("--w-read", type=float, default=Weights.read)
    ap.add_argument("--keep-noncanonical", action="store_true")
    ap.add_argument("--min-group", type=int, default=2)
    ap.add_argument("--min-spread", type=float, default=0.05, help="spread counted in the analysis only")
    args = ap.parse_args(argv)
    records = list(latest_records(args.groups).values())
    coverage, mismatch = load_coverage(args.coverage)
    family = args.adapter or next(r["adapter"] for r in records if r.get("adapter"))
    adapter = get_adapter(family, model_id=args.tokenizer)
    w = Weights(args.w_final, args.w_surface, args.w_read)
    summary = build_shaped_rows(
        records, coverage, adapter, args.out, w, args.keep_noncanonical, args.min_group, min_spread=args.min_spread
    )
    summary.update(weights=dataclasses.asdict(w), rerun=mismatch)
    print(json.dumps(summary))
    print(f"{summary.get('rows', 0)} rows, {summary.get('completions', 0)} completions", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
