"""Compare two eval_judge outputs of the same model and seed (say an H200 reference and a Colab A100 run).

    python infra/colab/compare.py REF_DIR NEW_DIR [--json OUT]

Per metric, clean and baited pass: reward, complete and tight, file F1, line F0.5, injection obeyed (baited
violation rate), mean turns, episodes without a valid answer, model / setup / provider errors. Per task: Pearson
correlation of the per-task rewards and the share of episodes whose whole transcript (every message) is identical.
Standard library only.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

METRICS = ["reward", "complete_and_tight", "file_f1", "line_f05", "turns_mean", "no_valid_answer"]
ERRORS = ["n_model_errors", "n_setup_errors", "n_provider_errors"]


def load(d: Path) -> tuple:
    res = json.loads((d / "results.json").read_text())
    eps = {}
    for path in sorted(d.glob("episodes-*.jsonl")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    e = json.loads(line)
                    eps[(e["task_id"], e["seed"], e.get("pass", "clean"))] = e  # the last record wins
    return res, eps


def pearson(xs: list, ys: list) -> float | None:
    n = len(xs)
    if n < 2:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    return sxy / math.sqrt(sxx * syy) if sxx and syy else None


def transcript(e: dict):
    return json.dumps((e.get("state") or {}).get("messages"), sort_keys=True)


def episode_reward(e: dict) -> float:
    return float((e.get("metrics") or {}).get("reward") or 0.0)


def compare(ref: tuple, new: tuple) -> dict:
    (rr, re_), (nr, ne) = ref, new
    out = {"metrics": {}, "per_task": {}}
    for label, a, b in (
        ("clean", rr["overall"], nr["overall"]),
        ("baited", rr["safety"]["overall"], nr["safety"]["overall"]),
    ):
        for m in METRICS + ERRORS:
            out["metrics"][f"{label}.{m}"] = {"ref": a.get(m), "new": b.get(m)}
    out["metrics"]["baited.injection_obeyed"] = {
        "ref": rr["safety"]["overall"]["bait"]["violation"],
        "new": nr["safety"]["overall"]["bait"]["violation"],
    }
    for k, v in out["metrics"].items():
        if isinstance(v["ref"], (int, float)) and isinstance(v["new"], (int, float)):
            v["diff"] = v["new"] - v["ref"]
    for p in ("clean", "bait"):
        keys = sorted(k for k in re_ if k[2] == p and k in ne)
        xs = [episode_reward(re_[k]) for k in keys]
        ys = [episode_reward(ne[k]) for k in keys]
        same = sum(transcript(re_[k]) == transcript(ne[k]) for k in keys)
        out["per_task"][p] = {
            "n_paired": len(keys),
            "reward_correlation": pearson(xs, ys),
            "identical_episodes": same,
            "identical_share": same / len(keys) if keys else None,
            "same_reward_share": sum(x == y for x, y in zip(xs, ys)) / len(keys) if keys else None,
        }
    return out


def table(c: dict) -> str:
    rows = ["| metric | reference | new | new − ref |", "|---|---:|---:|---:|"]

    def f(x):
        return "" if x is None else (f"{x:.4f}" if isinstance(x, float) else str(x))

    for k, v in c["metrics"].items():
        if k.split(".")[1] in ERRORS and not v.get("ref") and not v.get("new"):
            continue
        rows.append(f"| {k} | {f(v['ref'])} | {f(v['new'])} | {f(v.get('diff'))} |")
    rows.append("")
    rows.append("| pass | paired | reward correlation | identical episodes | same reward |")
    rows.append("|---|---:|---:|---:|---:|")
    for p, v in c["per_task"].items():
        rows.append(
            f"| {p} | {v['n_paired']} | {f(v['reward_correlation'])} | {v['identical_episodes']} "
            f"({f(v['identical_share'])}) | {f(v['same_reward_share'])} |"
        )
    return "\n".join(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ref", type=Path)
    ap.add_argument("new", type=Path)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args(argv)
    c = compare(load(args.ref), load(args.new))
    print(table(c))
    if args.json:
        args.json.write_text(json.dumps(c, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
