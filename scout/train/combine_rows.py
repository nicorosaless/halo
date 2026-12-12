"""Join rows files of several kinds into one training file that Halo's loader accepts.

  python -m scout.train.combine_rows finals.fit.rows.jsonl explore.fit.rows.jsonl --out train.rows.jsonl

Final-answer rows carry `tools: null` and no `turn`; exploration rows carry the tools as JSON text and a `turn`.
Halo loads a file with the `datasets` JSON loader, which types every column from the first block of the file: a
file that starts with a run of rows whose `tools` is null cannot take a string later ("Couldn't cast", seen on
2026-12-07 with the files simply concatenated). So every row gets the same columns, in the same order, and the
rows are shuffled with a seed, which puts both kinds in the first block. The shuffle changes nothing in training:
Halo's sampler draws the rows in its own seeded order.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

# rewards_final and coverage: per-completion analysis columns of shaped exploration rows (scout.train.shape_rows),
# null on other rows; expert: the index of the hindsight expert's completion (scout.train.expert_rows), null on
# rows without one. Halo drops them at tokenization like task_id.
COLUMNS = (
    "prompt",
    "completions",
    "rewards",
    "tools",
    "turn",
    "task_id",
    "canonical",
    "n_distinct_rewards",
    "rewards_final",
    "coverage",
    "expert",
)
REQUIRED = ("prompt", "completions", "rewards", "task_id")


def combine(row_lists: list[list[dict]], seed: int = 0) -> list[dict]:
    rows = []
    for row_list in row_lists:
        for row in row_list:
            unknown = set(row) - set(COLUMNS)
            missing = [name for name in REQUIRED if name not in row]
            if unknown or missing:
                raise ValueError(
                    f"row of task {row.get('task_id')!r}: unknown columns {sorted(unknown)}, missing {missing}"
                )
            rows.append({name: row.get(name) for name in COLUMNS})
    random.Random(seed).shuffle(rows)
    return rows


def first_block_has_every_kind(rows: list[dict], block: int = 200) -> bool:
    """Whether the first `block` rows hold a string and a null `tools`, when the file has both."""
    kinds = {type(row["tools"]) for row in rows}
    return {type(row["tools"]) for row in rows[:block]} == kinds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("rows", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    row_lists = []
    for path in args.rows:
        with path.open(encoding="utf-8") as handle:
            row_lists.append([json.loads(line) for line in handle if line.strip()])
    rows = combine(row_lists, args.seed)
    if not first_block_has_every_kind(rows):
        raise SystemExit("the first 200 rows miss a kind of row; try another --seed")
    with args.out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    by_turn: dict[str, int] = {}
    for row in rows:
        key = "final" if row["turn"] is None else f"turn{row['turn']}"
        by_turn[key] = by_turn.get(key, 0) + 1
    print(
        json.dumps(
            {
                "rows": len(rows),
                "completions": sum(len(r["rewards"]) for r in rows),
                "rows_by_kind": dict(sorted(by_turn.items())),
                "seed": args.seed,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
