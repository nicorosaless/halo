"""Row files of v7.1: v7 without merged turns, with the T3g supported answer, weighted by task.

Inputs, per model: the final-answer groups (sample_finals) with their T3g supported answers
(scout.train.supported_answers --mode t3g), the v7 control rows (scout.train.v7_rows), the tasks, the ids to leave
out, and the v7 pilot task ids.

<prefix>_v71.finals.grpo.rows.jsonl
  One row per final-answer group: the model's usable finals plus the T3g supported answer when the group has one,
  each with its graded reward. Same rules as v7 (scout.train.v7_rows.final_rows): at least 3 finals without a tool
  call, rewards spanning at least 0.05, or samples tied and the supported answer strictly above every one.
<prefix>_v71.grpo.rows.jsonl
  The exploration rows of the v7 control file, line for line (the model's samples only, shaped c2 reward, groups
  whose samples all have the same coverage left out), plus the rows of the finals file. No merged turn.
<prefix>_v71.sft.rows.jsonl
  One row per T3g supported answer strictly above the mean of its group's usable finals; the conversation with the
  supported answer as the last assistant message. Every one follows the final-phase user message.
<name>.weighted.rows.jsonl
  Rule big4x_nonpy2x: every row of a task from a repository of 500 files or more written 4 times, of another
  non-Python task with several gold files 2 times, of the rest once. Weights are per task, so all copies of a row
  belong to one task; the v7.1 configs set no validation share (Halo then holds out nothing), so no copy can be on
  both sides of a split.
pilot/<name>
  The same files cut to the v7 pilot task ids, so v7.1 arms compare with the v7 pilot.

  python -m scout.train.v71_rows --prefix qwen9b --adapter qwen --finals round2/qwen9b_f2.groups.jsonl \\
      --supported v7.1/qwen9b_f2.supported.t3g.jsonl --control v7/qwen9b_v7.control.rows.jsonl \\
      --tasks train.jsonl --exclude v7/excluded_all.txt --pilot-ids v7/pilot/qwen9b_pilot_task_ids.txt \\
      --eval eval.jsonl --out-dir v7.1
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

from scout.train import merged_turns as MT
from scout.train import v7_rows as V7

BIG_FILES = 500
SEED = 20261208
SAME = 1e-9


def weight(t: dict) -> int:
    """big4x_nonpy2x: 4 for a repository of BIG_FILES files or more, 2 for another non-Python task with several gold
    files, 1 otherwise."""
    if t["repo_files"] >= BIG_FILES:
        return 4
    if t["language"] != "python" and t["n_gold"] > 1:
        return 2
    return 1


def weighted(rows: list, info: dict, seed: int) -> list:
    return V7.shuffle([r for r in rows for _ in range(weight(info[r.task_id]))], seed + 1)


class Raw:
    """A row kept as the exact text of its line."""

    __slots__ = ("task_id", "tools_null", "after", "text")

    def __init__(self, text: str):
        row = json.loads(text)
        self.task_id = row["task_id"]
        self.tools_null = row.get("tools") is None
        self.after = row.get("after")
        self.text = text


def zeroed_completions(row: dict) -> int:
    """Completions of a control exploration row that got no credit for their own turn: the shaped reward equals
    0.5 x the branch reward although the turn's coverage was positive (scout.train.shape_rows: a branch whose finals
    violated the bait, or that has none)."""
    n = 0
    for r, rf, cov in zip(row["rewards"], row.get("rewards_final") or [], row.get("coverage") or []):
        if rf is None or not cov:
            continue
        dense = 0.25 * cov[0] + 0.25 * cov[1]
        if dense > SAME and abs(r - 0.5 * rf) <= SAME:
            n += 1
    return n


def explore_from_control(path: Path, skip: set, stats: Counter) -> list:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            text = line.rstrip("\n")
            row = json.loads(text)
            if row.get("turn") is None:
                stats["control_final_rows_replaced"] += 1
                continue
            if row["task_id"] in skip:
                raise SystemExit(f"{path}: left-out task {row['task_id']} in the control file")
            if row.get("extra") is not None or row.get("extra_kind"):
                raise SystemExit(f"{path}: an extra alternative in a control row")
            stats[f"explore_rows_t{row['turn']}"] += 1
            z = zeroed_completions(row)
            if z:
                stats["explore_rows_with_zeroed_completions"] += 1
                stats["explore_zeroed_completions"] += z
            stats["explore_completions"] += len(row["rewards"])
            out.append(Raw(text))
    return out


def mix(rows: list, info: dict) -> dict:
    n = len(rows)
    if not n:
        return {"rows": 0}
    ts = [info[r.task_id] for r in rows]
    return {
        "rows": n,
        "tasks": len({r.task_id for r in rows}),
        "big_repo": round(sum(t["repo_files"] >= BIG_FILES for t in ts) / n, 4),
        "several_gold": round(sum(t["n_gold"] > 1 for t in ts) / n, 4),
        "python": round(sum(t["language"] == "python" for t in ts) / n, 4),
        "final_rows": round(sum(r.tools_null for r in rows) / n, 4),
    }


def eval_mix(path: Path | None) -> dict:
    """Sizes and languages of the eval tasks (nothing else is read from them)."""
    if not path or not path.exists():
        return {}
    big = py = n = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                t = json.loads(line)
                n += 1
                big += int(t.get("repo_files") or 0) >= BIG_FILES
                py += (t.get("language") or "") == "python"
    return {"tasks": n, "big_repo": round(big / n, 4), "python": round(py / n, 4)}


def main(argv=None) -> int:
    from scout.chat import get_adapter

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--adapter", required=True, choices=["qwen", "ministral"])
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--finals", type=Path, required=True)
    ap.add_argument("--supported", type=Path, required=True)
    ap.add_argument("--control", type=Path, required=True, help="the v7 control rows")
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--exclude", type=Path, required=True)
    ap.add_argument("--pilot-ids", type=Path, required=True)
    ap.add_argument("--eval", type=Path)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args(argv)
    t0 = time.monotonic()
    skip = MT.read_ids(args.exclude)
    info = V7.task_info(args.tasks)
    adapter = get_adapter(args.adapter, model_id=args.tokenizer)
    stats, lens = Counter(), {}
    sup = {}
    with open(args.supported, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r.get("mode") != "t3g":
                    raise SystemExit(f"{args.supported}: a record not made with --mode t3g")
                sup[r["task_id"]] = r
    finals, sft = [], []
    index = MT.index_records(args.finals)
    for tid, off in sorted(index.items(), key=lambda kv: kv[1])[: args.limit]:
        if tid in skip:
            stats["final_records_left_out"] += 1
            continue
        rec = MT.read_at(args.finals, off)
        if rec.get("error_kind") or not rec.get("finals"):
            stats["final_records_skipped"] += 1
            continue
        V7.final_rows(rec, sup.get(tid), adapter, stats, lens, finals, sft)
    for r in sft:
        if r.after != "user":
            raise SystemExit(f"an SFT row of {r.task_id} follows a {r.after} message")
    print(f"finals: {len(finals)} rows, sft {len(sft)}, {time.monotonic() - t0:.0f}s", file=sys.stderr, flush=True)
    explore = explore_from_control(args.control, skip, stats)
    p = args.prefix
    files = {
        f"{p}_v71.grpo.rows.jsonl": V7.shuffle(explore + finals, args.seed),
        f"{p}_v71.finals.grpo.rows.jsonl": V7.shuffle(finals, args.seed),
        f"{p}_v71.sft.rows.jsonl": V7.shuffle(sft, args.seed),
    }
    for name in list(files):
        files[name.replace(".rows.jsonl", ".weighted.rows.jsonl")] = weighted(files[name], info, args.seed)
    pilot = set(args.pilot_ids.read_text().split())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "pilot").mkdir(exist_ok=True)
    written, mixes = {}, {}
    for name, rows in files.items():
        if not V7.first_block_has_every_kind(rows):
            raise SystemExit(f"{name}: the first 200 rows miss a kind of row; try another --seed")
        V7.write_jsonl(args.out_dir / name, rows)
        cut = [r for r in rows if r.task_id in pilot]
        V7.write_jsonl(args.out_dir / "pilot" / name.replace("_v71.", "_v71.pilot."), cut)
        written[name] = {"rows": len(rows), "pilot_rows": len(cut), "tasks": len({r.task_id for r in rows})}
        mixes[name] = mix(rows, info)
        mixes["pilot/" + name.replace("_v71.", "_v71.pilot.")] = mix(cut, info)
    sw = [weight(info[r.task_id]) for r in files[f"{p}_v71.sft.rows.jsonl"]]
    report = {
        "prefix": p,
        "files": written,
        "mix": mixes,
        "eval_mix": eval_mix(args.eval),
        "weights_sft_rows": dict(Counter(sw)),
        "counts": dict(sorted(stats.items())),
        "distributions": {k: V7._summary(v) for k, v in sorted(lens.items())},
        "supported": _supported_summary(sup, skip),
        "seed": args.seed,
        "seconds": round(time.monotonic() - t0, 1),
    }
    (args.out_dir / f"{p}_v71.report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({"files": written, "seconds": report["seconds"]}))
    return 0


def _supported_summary(sup: dict, skip: set) -> dict:
    """Over every final state not left out: coverage (share with a supported answer), its reward against the best
    and mean usable sample (over states with one), files per answer and range widths."""
    recs = [r for t, r in sup.items() if t not in skip]
    ok = [r for r in recs if r.get("status") == "ok"]
    with_s = [r for r in ok if r.get("sample_rewards")]
    states = [r for r in recs if r.get("status") != "record_skipped"]
    return {
        "states": len(states),
        "status": dict(Counter(r.get("status") for r in recs)),
        "coverage": round(len(ok) / max(1, len(states)), 4),
        "files_per_answer": round(statistics.fmean(len(r["cited"]) for r in ok), 3) if ok else None,
        "reward_mean": round(statistics.fmean(r["reward"] for r in with_s), 4) if with_s else None,
        "best_sample_mean": round(statistics.fmean(max(r["sample_rewards"]) for r in with_s), 4) if with_s else None,
        "sample_mean_mean": round(statistics.fmean(statistics.fmean(r["sample_rewards"]) for r in with_s), 4) if with_s else None,
        "reward_all_states": round(sum(r["reward"] for r in ok) / max(1, len(states)), 4),
        "strictly_best": round(sum(r["reward"] > max(r["sample_rewards"]) + 1e-12 for r in with_s) / max(1, len(with_s)), 4),
        "below_best": round(sum(r["reward"] < max(r["sample_rewards"]) - 1e-12 for r in with_s) / max(1, len(with_s)), 4),
        "range_width": V7._summary([b - a + 1 for r in ok for _, runs in r["cited"] for a, b in runs]),
        "one_line_ranges": round(
            sum(a == b for r in ok for _, runs in r["cited"] for a, b in runs)
            / max(1, sum(len(runs) for r in ok for _, runs in r["cited"])),
            4,
        ),
        "metrics": {
            k: round(statistics.fmean(r["metrics"][k] for r in ok), 4)
            for k in ("file_precision", "file_recall", "file_f1", "line_f05", "complete_and_tight")
            if ok and all(k in r["metrics"] for r in ok)
        },
        "multi_gold_complete_and_tight": round(
            sum(r["metrics"].get("complete_and_tight", 0) for r in ok if r.get("n_gold_files", 0) > 1)
            / max(1, sum(r.get("n_gold_files", 0) > 1 for r in ok)),
            4,
        ),
    }


if __name__ == "__main__":
    raise SystemExit(main())
