"""Base against shipped adapter on the external set: paired differences with bootstrap intervals.

Reads scout.eval_judge output directories `<results>/<prefix>-s<seed>/episodes-*.jsonl` (clean pass only) and
writes the comparison fixed in research/external/PROTOCOL.md:

  - per task, the mean over the seeds both sides ran; difference = tuned minus base, averaged over tasks;
  - 95 % percentile bootstrap over tasks (10,000 resamples) and, as a sensitivity check, over repositories
    (each resample draws repositories and keeps all their tasks);
  - a pairing check: both sides of every (task, seed) started from the same first two messages and episode
    configuration, or the report refuses to compare them;
  - every selected task present on both sides in every seed, or the report says which are missing.

    python -m research.external.locbench.paired_report --results DIR --base ext-qwen-base --tuned ext-qwen-tuned \\
        --seeds 0 --tasks ~/.cache/halo-scout/extbench/locbench/tasks.jsonl --json OUT.json --md OUT.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from scout.data.common import read_jsonl

METRICS = (
    ("reward", "Reward", "score"),
    ("complete_and_tight", "Complete and tight", "rate"),
    ("file_f1", "File F1", "score"),
    ("file_precision", "File precision", "score"),
    ("file_recall", "File recall", "score"),
    ("line_f05", "Line F0.5", "score"),
    ("no_valid_answer", "Episodes without a valid answer", "rate"),
)
PRIMARY = "reward"
N_BOOT = 10_000
BOOT_SEED = 20261212


def load_side(results: Path, prefix: str, seeds: list) -> dict:
    """{(task_id, seed): episode} of the clean pass."""
    out = {}
    for s in seeds:
        d = results / f"{prefix}-s{s}"
        files = sorted(d.glob("episodes-*.jsonl"))
        if not files:
            raise SystemExit(f"no episodes in {d}")
        for f in files:
            for e in read_jsonl(f):
                if e.get("pass") == "clean" and e["seed"] == s:
                    out[(e["task_id"], s)] = e
    return out


def episode_values(e: dict) -> dict:
    m = e.get("metrics") or {}
    v = {k: float(m.get(k, 0.0)) for k, _, _ in METRICS if k != "no_valid_answer"}
    v["no_valid_answer"] = float(not e.get("n_cited"))
    return v


def start_key(e: dict) -> str:
    st = e.get("state") or {}
    blob = json.dumps([(st.get("messages") or [])[:2], st.get("config")], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def excluded(e: dict) -> bool:
    return e.get("error_kind") in ("provider", "setup") or "metrics" not in e


def per_task_means(side: dict, keys: list) -> dict:
    """{task_id: {metric: mean over seeds}} over the given (task, seed) keys."""
    acc: dict = defaultdict(lambda: defaultdict(list))
    for k in keys:
        for m, v in episode_values(side[k]).items():
            acc[k[0]][m].append(v)
    return {t: {m: sum(v) / len(v) for m, v in ms.items()} for t, ms in acc.items()}


def bootstrap(diffs: dict, groups: dict | None, n_boot: int, seed: int) -> tuple:
    """95 % percentile interval of the mean of diffs {task: d}; groups {task: cluster} resamples clusters."""
    rng = random.Random(seed)
    if groups:
        clusters: dict = defaultdict(list)
        for t, d in diffs.items():
            clusters[groups[t]].append(d)
        units = [clusters[c] for c in sorted(clusters)]
    else:
        units = [[diffs[t]] for t in sorted(diffs)]
    stats = []
    for _ in range(n_boot):
        draw = [units[rng.randrange(len(units))] for _ in units]
        vals = [x for u in draw for x in u]
        stats.append(sum(vals) / len(vals))
    stats.sort()
    return stats[int(0.025 * n_boot)], stats[int(0.975 * n_boot) - 1]


def compare(base: dict, tuned: dict, tasks: list, seeds: list, n_boot: int = N_BOOT, boot_seed: int = BOOT_SEED):
    repo = {t["id"]: t["repo"] for t in tasks}
    n_gold = {t["id"]: len(t["gold"]) for t in tasks}
    wanted = [(t["id"], s) for t in tasks for s in seeds]
    missing = {"base": [k for k in wanted if k not in base], "tuned": [k for k in wanted if k not in tuned]}
    both = [k for k in wanted if k in base and k in tuned]
    excl = [k for k in both if excluded(base[k]) or excluded(tuned[k])]
    mismatched = [k for k in both if start_key(base[k]) != start_key(tuned[k])]
    if mismatched:
        raise SystemExit(f"{len(mismatched)} task-seed pairs did not start from the same prompt, e.g. {mismatched[:3]}")
    keys = [k for k in both if k not in excl]
    b, t = per_task_means(base, keys), per_task_means(tuned, keys)

    def block(ids):
        rows = []
        for m, label, kind in METRICS:
            diffs = {i: t[i][m] - b[i][m] for i in ids}
            mean = lambda side: sum(side[i][m] for i in ids) / len(ids)  # noqa: E731
            d = sum(diffs.values()) / len(ids)
            rows.append(
                {
                    "metric": m,
                    "label": label,
                    "kind": kind,
                    "base": mean(b),
                    "tuned": mean(t),
                    "diff": d,
                    "ci_tasks": bootstrap(diffs, None, n_boot, boot_seed),
                    "ci_repos": bootstrap(diffs, repo, n_boot, boot_seed),
                    "n_tasks": len(ids),
                    "n_repos": len({repo[i] for i in ids}),
                    "tasks_better": sum(x > 1e-12 for x in diffs.values()),
                    "tasks_worse": sum(x < -1e-12 for x in diffs.values()),
                }
            )
        return rows

    ids = sorted(set(b) & set(t))
    blocks = {"all": block(ids)}
    one = [i for i in ids if n_gold[i] == 1]
    several = [i for i in ids if n_gold[i] > 1]
    if one:
        blocks["one_gold_file"] = block(one)
    if several:
        blocks["several_gold_files"] = block(several)
    per_seed = {}
    for s in seeds:
        ks = [k for k in keys if k[1] == s]
        if ks:
            per_seed[str(s)] = {
                side: sum(episode_values(eps[k])[PRIMARY] for k in ks) / len(ks)
                for side, eps in (("base", base), ("tuned", tuned))
            }
            per_seed[str(s)]["n"] = len(ks)
    primary = next(r for r in blocks["all"] if r["metric"] == PRIMARY)
    lo, hi = primary["ci_tasks"]
    verdict = "gain" if lo > 0 else "loss" if hi < 0 else "no detectable difference"
    return {
        "seeds": seeds,
        "n_selected": len(tasks),
        "missing": {k: [list(x) for x in v] for k, v in missing.items()},
        "excluded_pairs": [list(x) for x in excl],
        "pairs_compared": len(keys),
        "pairing_check": {"pairs": len(both), "mismatched": 0},
        "bootstrap": {"n": n_boot, "seed": boot_seed},
        "primary": PRIMARY,
        "verdict": verdict,
        "per_seed": per_seed,
        "blocks": blocks,
    }


def fmt(v, kind, diff=False):
    if kind == "rate":
        return f"{v * 100:+.1f} pp" if diff else f"{v * 100:.1f} %"
    return f"{v:+.3f}" if diff else f"{v:.3f}"


def markdown(rep: dict, title: str, base_name: str, tuned_name: str) -> str:
    lines = [
        f"# {title}",
        "",
        f"Base: {base_name}. Tuned: {tuned_name}. Seeds {', '.join(map(str, rep['seeds']))}; clean pass only. "
        f"{rep['pairs_compared']} task-seed pairs compared of {rep['n_selected'] * len(rep['seeds'])} wanted; "
        f"{len(rep['excluded_pairs'])} excluded for setup or provider errors. Every pair started from the same prompt. "
        f"Difference: tuned minus base, per task mean over seeds. 95 % CI: percentile bootstrap, "
        f"{rep['bootstrap']['n']} resamples, seed {rep['bootstrap']['seed']}, over tasks and over repositories.",
        "",
        f"Primary metric ({rep['primary']}, fixed in PROTOCOL.md): **{rep['verdict']}**.",
    ]
    if len(rep.get("per_seed", {})) > 1:
        lines += ["", f"Primary metric by seed (unpaired means over the tasks of that seed):", "",
                  "| Seed | Base | Tuned | Difference |", "|---|---|---|---|"]
        for s, v in rep["per_seed"].items():
            lines.append(f"| {s} | {v['base']:.3f} | {v['tuned']:.3f} | {v['tuned'] - v['base']:+.3f} |")
    names = {"all": "All tasks", "one_gold_file": "One gold file", "several_gold_files": "Several gold files"}
    for key, rows in rep["blocks"].items():
        lines += ["", f"## {names[key]} ({rows[0]['n_tasks']} tasks, {rows[0]['n_repos']} repositories)", ""]
        lines += ["| Metric | Base | Tuned | Difference | 95 % CI, tasks | 95 % CI, repositories | Better / worse |",
                  "|---|---|---|---|---|---|---|"]
        for r in rows:
            k = r["kind"]
            ci = lambda c: f"[{fmt(c[0], k, True)}, {fmt(c[1], k, True)}]"  # noqa: E731
            lines.append(
                f"| {r['label']} | {fmt(r['base'], k)} | {fmt(r['tuned'], k)} | {fmt(r['diff'], k, True)} | "
                f"{ci(r['ci_tasks'])} | {ci(r['ci_repos'])} | {r['tasks_better']} / {r['tasks_worse']} |"
            )
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--tuned", required=True)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--title", default="External localization benchmark: base and shipped adapter")
    ap.add_argument("--base-name", default="base model")
    ap.add_argument("--tuned-name", default="base model with the shipped adapter")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--md", type=Path)
    a = ap.parse_args(argv)
    seeds = [int(s) for s in a.seeds.split(",")]
    tasks = read_jsonl(a.tasks)
    rep = compare(load_side(a.results, a.base, seeds), load_side(a.results, a.tuned, seeds), tasks, seeds)
    rep.update(base=a.base, tuned=a.tuned)
    if a.json:
        a.json.write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n")
    md = markdown(rep, a.title, a.base_name, a.tuned_name)
    if a.md:
        a.md.write_text(md)
    print(md)


if __name__ == "__main__":
    main()
