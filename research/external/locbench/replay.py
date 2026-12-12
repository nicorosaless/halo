"""Recompute the primary Loc-Bench estimates without access to episode text."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

from .paired_report import BOOT_SEED, N_BOOT, bootstrap, load_side, start_key

OUT = Path(__file__).resolve().parents[1] / "results"
MODELS = {"qwen": "qwen3.5-9b", "ministral": "ministral3-8b"}
SEEDS = [0, 1, 2]
TABLE = OUT / "paired-rewards.csv"


def extract(cache):
    tasks = [
        json.loads(line)
        for line in (cache / "locbench/tasks.jsonl").read_text().splitlines()
    ]
    rows = []
    for model in MODELS:
        base, tuned = [
            load_side(cache / "results", f"ext-{model}-{side}", SEEDS)
            for side in ("base", "tuned")
        ]
        for task in tasks:
            for seed in SEEDS:
                k = task["id"], seed
                a, b = base[k], tuned[k]
                if start_key(a) != start_key(b) or a.get("error") or b.get("error"):
                    raise ValueError(k)
                rows.append(
                    [
                        model,
                        task["repo"],
                        k[0],
                        seed,
                        a["metrics"]["reward"],
                        b["metrics"]["reward"],
                    ]
                )
    with TABLE.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["model", "repo", "task", "seed", "base", "tuned"])
        writer.writerows(rows)


def verify():
    with TABLE.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 510
    repos = {r["task"]: r["repo"] for r in rows}
    assert len(repos) == 85 and len(set(repos.values())) == 61
    for model, name in MODELS.items():
        by_key = {(r["task"], int(r["seed"])): r for r in rows if r["model"] == model}
        assert set(by_key) == {(t, s) for t in repos for s in SEEDS}
        assert all(repos[t] == r["repo"] for (t, _), r in by_key.items())
        data = json.loads((OUT / (name + ".json")).read_text())
        primary = data["blocks"]["all"][0]
        scores = {}
        for side in ("base", "tuned"):
            scores[side] = {
                t: mean(float(by_key[t, s][side]) for s in SEEDS) for t in repos
            }
            assert math.isclose(
                mean(scores[side].values()), primary[side], abs_tol=1e-12
            )
            for s in SEEDS:
                assert math.isclose(
                    mean(float(by_key[t, s][side]) for t in repos),
                    data["per_seed"][str(s)][side],
                    abs_tol=1e-12,
                )
        diff = {t: scores["tuned"][t] - scores["base"][t] for t in sorted(repos)}
        assert math.isclose(mean(diff.values()), primary["diff"], abs_tol=1e-12)
        for groups, field in [(None, "ci_tasks"), (repos, "ci_repos")]:
            ci = bootstrap(diff, groups, N_BOOT, BOOT_SEED)
            assert all(
                math.isclose(x, y, abs_tol=1e-12)
                for x, y in zip(ci, primary[field], strict=True)
            )
        print(name, "255 paired rewards, seed means and both intervals verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract", type=Path)
    args = parser.parse_args()
    if args.extract:
        extract(args.extract)
    verify()
