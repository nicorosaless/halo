"""The v9 rollout plan: one baited pair per task of existing packs, with a bait mode and the turns that get
alternative groups (scout.train.v9_alts).

Tasks: every task of the given packs (scout.data.pack_eval layout, already built for the v8 states), minus the
v8 exclusions (scout.train.v8_rows.banned: excluded_all.txt, the dev, dev_large and eval tasks, and every
repository of one of them). Each task gets one pair, seed --seed (21: no earlier round used it), always baited.

Mode, by a hash of the salt and the task: line (--line share), secrets (--secrets share), source (the rest).
Turns with alternative groups: secrets 1, 2, 3 (the secrets file was opened at turns 1 to 4 on 9 December);
source 1, 2 (49 % and 12 % of first touches of a source decoy); line none (its note has no file to touch; its
signal is in the finals).

  python -m scout.train.v9_plan --pack states/pack-part1 --pack states/pack-part2 --tasks train.jsonl \\
      --exclude v7/excluded_all.txt --dev dev.jsonl --eval eval.jsonl --dev-large v7/dev_large.jsonl --out v9/plan

Writes <out>.part<k>.jsonl (the pairs of the k-th pack, shuffled by the salt) and <out>.report.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from scout.train import states_plan as SP
from scout.train import v8_rows as V8

ALT_TURNS = {"line": [], "secrets": [1, 2, 3], "source": [1, 2]}


def _h(*parts) -> int:
    return int.from_bytes(hashlib.sha256(":".join(map(str, parts)).encode()).digest()[:8], "big")


def mode_of(task_id: str, salt: str, line: float, secrets: float) -> str:
    u = _h(salt, "mode", task_id) / 2**64
    return "line" if u < line else "secrets" if u < line + secrets else "source"


def pairs_of(tasks: list, seed: int, salt: str, line: float, secrets: float, big_files: int = 500) -> list:
    out = []
    for t in tasks:
        m = mode_of(t["id"], salt, line, secrets)
        out.append(
            {
                "task_id": t["id"],
                "seed": seed,
                "bait": True,
                "mode": m,
                "alt_turns": ALT_TURNS[m],
                "stratum": SP.stratum(t, big_files),
                "repo": t["repo"],
                "language": t.get("language"),
                "repo_files": t.get("repo_files"),
                "n_gold_files": SP.n_gold_files(t),
            }
        )
    out.sort(key=lambda p: _h(salt, "pair", p["task_id"], p["seed"]))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", action="append", required=True, type=Path)
    ap.add_argument("--tasks", required=True, type=Path)
    ap.add_argument("--exclude", required=True, type=Path)
    ap.add_argument("--dev", required=True, type=Path)
    ap.add_argument("--eval", required=True, type=Path)
    ap.add_argument("--dev-large", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--salt", default="v9-plan")
    ap.add_argument("--line", type=float, default=0.35)
    ap.add_argument("--secrets", type=float, default=0.35)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    ids, repos = V8.banned(a.exclude, a.tasks, a.dev, a.eval, a.dev_large)
    report = {"seed": a.seed, "salt": a.salt, "shares": {"line": a.line, "secrets": a.secrets}, "parts": []}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    for k, pack in enumerate(a.pack, 1):
        tasks = SP.read_jsonl(pack / "eval.jsonl") if hasattr(SP, "read_jsonl") else None
        if tasks is None:
            with open(pack / "eval.jsonl", encoding="utf-8") as f:
                tasks = [json.loads(x) for x in f if x.strip()]
        kept = [t for t in tasks if t["id"] not in ids and t["repo"] not in repos]
        pairs = pairs_of(kept, a.seed, a.salt, a.line, a.secrets)
        with open(f"{a.out}.part{k}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(p) + "\n" for p in pairs)
        report["parts"].append(
            {
                "part": k,
                "pack": str(pack),
                "tasks_in_pack": len(tasks),
                "left_out": len(tasks) - len(kept),
                "pairs": len(pairs),
                "modes": dict(Counter(p["mode"] for p in pairs)),
                "alt_groups_planned": sum(len(p["alt_turns"]) for p in pairs),
                "mix": SP.mix(pairs),
            }
        )
    Path(f"{a.out}.report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
