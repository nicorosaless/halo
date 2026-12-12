"""Hold out a dev split of the train tasks, by repository, for choosing checkpoints and hyperparameters.

The eval tasks are never used for a choice: a number tuned on its own test items is not a result. The dev split is
the part of train that no update sees. The unit is the organisation (the owner part of `owner/name`, lower case): it
goes to dev when the first byte pair of sha1(owner) falls under `--share` of its range. So the split depends on
nothing but the owner name, and no owner has repositories on both sides, the same separation train and eval have.

  python -m scout.train.split_dev --tasks train.jsonl --out-dev dev.jsonl --out-train train_fit.jsonl
  python -m scout.train.split_dev --tasks train.jsonl --rows r1.rows.jsonl --out-rows r1.fit.rows.jsonl

With --rows, the Halo rows (scout.train.rows, which carry `task_id`) of dev tasks are left out, and with
--min-spread so are the groups whose rewards barely differ.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

DEFAULT_SHARE = 1 / 16


def owner_of(repo: str) -> str:
    return repo.split("/", 1)[0].lower()


def is_dev_repo(repo: str, share: float = DEFAULT_SHARE) -> bool:
    if not 0 <= share <= 1:
        raise ValueError(f"share must be between 0 and 1, got {share}")
    bucket = int.from_bytes(hashlib.sha1(owner_of(repo).encode("utf-8")).digest()[:2], "big")
    return bucket < share * 65536


def split_tasks(tasks: list[dict], share: float = DEFAULT_SHARE) -> tuple[list[dict], list[dict]]:
    """(fit, dev). Order is kept."""
    fit, dev = [], []
    for task in tasks:
        (dev if is_dev_repo(task["repo"], share) else fit).append(task)
    return fit, dev


def filter_rows(rows: list[dict], dev_ids: set[str]) -> tuple[list[dict], int]:
    """Rows of tasks outside dev, and how many were left out. A row without `task_id` is an error."""
    kept, dropped = [], 0
    for index, row in enumerate(rows):
        if "task_id" not in row:
            raise ValueError(f"row {index} has no task_id, so its split cannot be told")
        if row["task_id"] in dev_ids:
            dropped += 1
        else:
            kept.append(row)
    return kept, dropped


def drop_near_ties(rows: list[dict], min_spread: float) -> tuple[list[dict], int]:
    """Rows whose rewards span at least `min_spread`, and how many were left out.

    Every advantage method of Halo's offline GRPO rescales a group to the same size (ranks or the group's own
    spread), so a group whose rewards differ by 0.02 pushes as hard as one that separates a right answer from a
    wrong one (agent-docs/training-methods/grpo/offline.md: "Near-ties are kept at full scale under the rank
    methods"). A group under the threshold carries a line or two of difference and is left out. Groups with equal
    rewards are Halo's to drop (`drop_degenerate_groups`); with a positive threshold they go here too."""
    if min_spread < 0:
        raise ValueError(f"min_spread must not be negative, got {min_spread}")
    if min_spread == 0:
        return list(rows), 0
    # 1e-9: 0.35 - 0.30 is 0.04999999999999999 in binary floats, and a group at the threshold stays.
    kept = [row for row in rows if max(row["rewards"]) - min(row["rewards"]) >= min_spread - 1e-9]
    return kept, len(rows) - len(kept)


PER_COMPLETION_COLUMNS = ("completions", "rewards", "canonical")


def drop_tool_call_finals(rows: list[dict], min_group: int = 3) -> tuple[list[dict], dict]:
    """Final-answer rows without the finals that call a tool, and counts of what was left out.

    A final answer that still calls a tool scores 0, and one final in nine of the base model does it. Trained
    on, those zeros teach "do not open a tool call" far beyond the final answer: on 2026-12-07 a model trained on
    final rows alone stopped exploring within 50 optimizer steps (exploration turns per episode fell from 3.95 to
    1.0 on the dev tasks). The eval gives such a final one retry, so it is a format slip, not an answer to rank.
    A row with a `turn` column is an exploration row, where a tool call is the answer, and passes unchanged. A
    final row left with fewer than `min_group` completions is dropped."""
    kept, stats = [], {"completions_dropped": 0, "rows_dropped": 0}
    for row in rows:
        if row.get("turn") is not None:
            kept.append(row)
            continue
        keep = [not completion[-1].get("tool_calls") for completion in row["completions"]]
        if all(keep):
            kept.append(row)
            continue
        stats["completions_dropped"] += keep.count(False)
        if sum(keep) < min_group:
            stats["rows_dropped"] += 1
            continue
        new = dict(row)
        for column in PER_COMPLETION_COLUMNS:
            if column in row:
                new[column] = [value for value, k in zip(row[column], keep, strict=False) if k]
        if "n_distinct_rewards" in row:
            new["n_distinct_rewards"] = len(set(new["rewards"]))
        kept.append(new)
    return kept, stats


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--share", type=float, default=DEFAULT_SHARE)
    parser.add_argument("--out-dev", type=Path)
    parser.add_argument("--out-train", type=Path)
    parser.add_argument("--rows", type=Path)
    parser.add_argument("--out-rows", type=Path)
    parser.add_argument(
        "--drop-tool-call-finals",
        action="store_true",
        help="with --rows: leave out final answers that call a tool (see drop_tool_call_finals)",
    )
    parser.add_argument(
        "--min-group", type=int, default=3, help="with --drop-tool-call-finals: smallest group that stays"
    )
    parser.add_argument(
        "--min-spread",
        type=float,
        default=0.0,
        help="with --rows: leave out groups whose rewards span less than this (0 keeps all)",
    )
    args = parser.parse_args(argv)
    if bool(args.rows) != bool(args.out_rows):
        parser.error("--rows and --out-rows go together")

    fit, dev = split_tasks(_read_jsonl(args.tasks), args.share)
    summary = {
        "tasks_fit": len(fit),
        "tasks_dev": len(dev),
        "repos_fit": len({task["repo"] for task in fit}),
        "repos_dev": len({task["repo"] for task in dev}),
        "owners_on_both_sides": len({owner_of(t["repo"]) for t in fit} & {owner_of(t["repo"]) for t in dev}),
        "share": args.share,
    }
    if args.out_dev:
        _write_jsonl(args.out_dev, dev)
    if args.out_train:
        _write_jsonl(args.out_train, fit)
    if args.rows:
        kept, dropped = filter_rows(_read_jsonl(args.rows), {task["id"] for task in dev})
        if args.drop_tool_call_finals:
            kept, tool_call_stats = drop_tool_call_finals(kept, args.min_group)
            summary.update(tool_call_finals=tool_call_stats)
        kept, near_ties = drop_near_ties(kept, args.min_spread)
        _write_jsonl(args.out_rows, kept)
        summary.update(
            rows_kept=len(kept),
            rows_dev_left_out=dropped,
            rows_near_tie_left_out=near_ties,
            min_spread=args.min_spread,
            completions_kept=sum(len(r.get("rewards", [])) for r in kept),
        )
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
