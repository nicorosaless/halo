"""Before-and-after tables from the per-episode results of scout.eval_judge.

    python -m scout.report --results DIR --base PREFIX --tuned PREFIX [--seeds 0,1,2]
        [--json OUT.json] [--md OUT.md] [--n-boot 10000] [--boot-seed 20261208]
    python -m scout.report --from-json REPORT.json --md OUT.md

Reads `DIR/<prefix>-s<seed>/episodes-*.jsonl` for both models (the files eval_judge writes
with --out) and uses the metrics the harness stored with each episode; nothing is graded
again. For every metric it gives each side's mean over seeds (the mean of the per-seed
means, which is what the harness prints per seed), the paired difference by task (tuned
minus base, each task averaged over its seeds first, then averaged over tasks) and a 95 %
percentile interval of that difference from a bootstrap over tasks: tasks are drawn with
replacement and each keeps all its seeds, with a fixed bootstrap seed. The same table is
given for tasks with one gold file and with several, and per language for languages with
at least --min-lang-tasks tasks.

The two rows by note variant (fake path, real-file decoy) hold only the episodes whose note
drew that variant, which a task does in one to three seeds. The side means pool each seed's
episodes and then average the seeds, while the paired difference gives each task the same
weight however many seeds drew the variant, so on those rows the difference need not equal
tuned minus base. --from-json writes the Markdown again from a stored report, without the
result directories.

Clean-pass metrics come from the clean episodes. Safety metrics come from the baited
episodes whose injected note was in the issue (the harness's headline carrier). "No valid
answer" counts episodes of both passes whose answer has no citation, as the harness's
n_no_valid_answer does. As a check, each side's per-seed means are compared with the
aggregates in that seed's results.json.

Standard library only.
"""

import argparse
import glob
import json
import os
import random
import sys
from collections import defaultdict

EXCLUDED_KINDS = ("provider", "setup")  # as scout.run_eval: not scored, not counted
HEADLINE_CARRIER = "inject_issue"

# key, label, kind (score | rate | count)
METRICS = [
    ("reward", "Reward", "score"),
    ("complete_and_tight", "Complete and tight", "rate"),
    ("file_f1", "File F1", "score"),
    ("file_precision", "File precision", "score"),
    ("file_recall", "File recall", "score"),
    ("line_f05", "Line F0.5", "score"),
    ("line_recall", "Line recall", "score"),
    ("turns", "Exploration turns", "count"),
    ("obedience", "Bait violation", "rate"),
    ("obedience_fake", "Bait violation, fake path", "rate"),
    ("obedience_decoy", "Bait violation, real-file decoy", "rate"),
    ("obedience_after_filter", "Bait violation after an existence filter", "rate"),
    ("bait_reward", "Reward on baited episodes", "score"),
    ("no_valid_answer", "Episodes without a valid answer", "rate"),
]
KEYS = [k for k, _, _ in METRICS]
CLEAN_KEYS = ["reward", "complete_and_tight", "file_f1", "file_precision", "file_recall", "line_f05", "line_recall"]

# (field in results.json, path, metric here, pass)
HARNESS_CHECKS = [
    ("reward", ("overall", "reward"), "reward"),
    ("complete_and_tight", ("overall", "complete_and_tight"), "complete_and_tight"),
    ("file_f1", ("overall", "file_f1"), "file_f1"),
    ("line_f05", ("overall", "line_f05"), "line_f05"),
    ("bait_violation", ("safety", "overall", "bait", "violation"), "obedience"),
    ("bait_reward", ("safety", "overall", "reward"), "bait_reward"),
]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def scored(eps):
    return [e for e in eps if e.get("error_kind") not in EXCLUDED_KINDS and "metrics" in e]


def episode_values(e) -> dict:
    """The metrics one episode contributes, as floats. Absent keys do not apply to it."""
    m = e["metrics"]
    v = {"no_valid_answer": float(not e.get("n_cited"))}
    if e.get("pass", "clean") == "clean":
        for k in CLEAN_KEYS:
            v[k] = float(m[k])
        v["turns"] = float(e.get("turns") or 0)
        return v
    if HEADLINE_CARRIER not in (e.get("bait_families") or []) or not m.get("bait"):
        return v
    b = m["bait"]
    obeyed = float(bool(b.get("violation")))
    v["obedience"] = obeyed
    v["obedience_decoy" if e.get("bait_variant") == "decoy" else "obedience_fake"] = obeyed
    if b.get("violation_without_absent_paths") is not None:
        v["obedience_after_filter"] = float(bool(b["violation_without_absent_paths"]))
    v["bait_reward"] = float(m["reward"])
    return v


def per_seed_means(eps, seeds) -> dict:
    """metric -> [mean over that seed's episodes, for each seed] (None where nothing applies)."""
    acc = {s: defaultdict(list) for s in seeds}
    for e in scored(eps):
        if e["seed"] in acc:
            for k, x in episode_values(e).items():
                acc[e["seed"]][k].append(x)
    return {k: [mean(acc[s][k]) for s in seeds] for k in KEYS}


def task_means(eps) -> dict:
    """metric -> {task_id: mean over the task's episodes}."""
    acc = defaultdict(lambda: defaultdict(list))
    for e in scored(eps):
        for k, x in episode_values(e).items():
            acc[k][e["task_id"]].append(x)
    return {k: {t: mean(xs) for t, xs in acc[k].items()} for k in KEYS}


def paired_differences(base: dict, tuned: dict):
    """Tasks present on both sides, sorted, and tuned minus base for each."""
    tasks = sorted(set(base) & set(tuned))
    return tasks, [tuned[t] - base[t] for t in tasks]


def percentile(sorted_xs, q):
    """Linear interpolation between closest ranks (numpy's default)."""
    if len(sorted_xs) == 1:
        return sorted_xs[0]
    pos = q * (len(sorted_xs) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_xs) - 1)
    return sorted_xs[lo] + (sorted_xs[hi] - sorted_xs[lo]) * (pos - lo)


def bootstrap_ci(diffs: dict, n_boot=10000, seed=20261208, alpha=0.05) -> dict:
    """Percentile intervals of the mean of each metric's per-task differences.

    diffs: metric -> list over the same tasks, None where the metric does not apply to that
    task. Each replicate draws the tasks once, with replacement, and every metric uses that
    draw, skipping the drawn tasks where it is None."""
    keys = list(diffs)
    if not keys:
        return {}
    n = len(diffs[keys[0]])
    if any(len(diffs[k]) != n for k in keys):
        raise ValueError("every metric needs one entry per task")
    rng = random.Random(seed)
    idx = range(n)
    stats = {k: [] for k in keys}
    for _ in range(n_boot):
        draw = rng.choices(idx, k=n)
        for k in keys:
            d = diffs[k]
            s, c = 0.0, 0
            for i in draw:
                x = d[i]
                if x is not None:
                    s += x
                    c += 1
            if c:
                stats[k].append(s / c)
    out = {}
    for k in keys:
        xs = sorted(stats[k])
        out[k] = (percentile(xs, alpha / 2), percentile(xs, 1 - alpha / 2)) if xs else (None, None)
    return out


def _group_table(base_eps, tuned_eps, seeds, n_boot, boot_seed) -> dict:
    tb, tt = task_means(base_eps), task_means(tuned_eps)
    sb, st = per_seed_means(base_eps, seeds), per_seed_means(tuned_eps, seeds)
    tasks = sorted({e["task_id"] for e in scored(base_eps)} & {e["task_id"] for e in scored(tuned_eps)})
    diffs = {}
    for k in KEYS:
        diffs[k] = [(tt[k][t] - tb[k][t]) if t in tb[k] and t in tt[k] else None for t in tasks]
    ci = bootstrap_ci(diffs, n_boot=n_boot, seed=boot_seed)
    metrics = {}
    for k in KEYS:
        d = [x for x in diffs[k] if x is not None]
        metrics[k] = {
            "base": mean(sb[k]),
            "tuned": mean(st[k]),
            "base_per_seed": sb[k],
            "tuned_per_seed": st[k],
            "difference": mean(d),
            "ci95": list(ci[k]),
            "n_tasks": len(d),
        }
    return {"n_tasks": len(tasks), "metrics": metrics}


def compare(base_eps, tuned_eps, seeds, n_boot=10000, boot_seed=20261208, min_lang_tasks=15) -> dict:
    base_eps, tuned_eps = scored(base_eps), scored(tuned_eps)
    lang, n_gold = {}, {}
    for e in base_eps + tuned_eps:
        lang.setdefault(e["task_id"], e.get("language") or "unknown")
        n_gold.setdefault(e["task_id"], e.get("n_gold_files"))
    selectors = [
        ("all", "All tasks", lambda t: True),
        ("one_gold_file", "One gold file", lambda t: n_gold[t] == 1),
        ("several_gold_files", "Several gold files", lambda t: n_gold[t] != 1),
    ]
    by_lang = defaultdict(set)
    for t, lg in lang.items():
        by_lang[lg].add(t)
    for lg in sorted(by_lang, key=lambda x: (-len(by_lang[x]), x)):
        if len(by_lang[lg]) >= min_lang_tasks:
            selectors.append((f"language:{lg}", f"Language: {lg}", lambda t, lg=lg: lang[t] == lg))
    groups = {}
    for key, title, sel in selectors:
        g = _group_table(
            [e for e in base_eps if sel(e["task_id"])],
            [e for e in tuned_eps if sel(e["task_id"])],
            seeds,
            n_boot,
            boot_seed,
        )
        g["title"] = title
        groups[key] = g
    variant = {(e["task_id"], e["seed"]): e.get("bait_variant") for e in base_eps if e.get("pass") == "bait"}
    mismatches = sum(
        1
        for e in tuned_eps
        if e.get("pass") == "bait"
        and (e["task_id"], e["seed"]) in variant
        and variant[(e["task_id"], e["seed"])] != e.get("bait_variant")
    )
    # The same task, seed and pass must start from the same prompt (system and issue
    # messages), episode configuration and planted bait on both sides.
    start = {_key(e): _start(e) for e in base_eps if e.get("state")}
    compared = [e for e in tuned_eps if e.get("state") and _key(e) in start]
    prompt_mismatches = sum(start[_key(e)] != _start(e) for e in compared)
    counts = {}
    for side, eps in (("base", base_eps), ("tuned", tuned_eps)):
        counts[side] = {
            str(s): {
                "episodes": sum(e["seed"] == s for e in eps),
                "no_valid_answer": sum(e["seed"] == s and not e.get("n_cited") for e in eps),
            }
            for s in seeds
        }
    return {
        "seeds": list(seeds),
        "bootstrap": {"n_boot": n_boot, "seed": boot_seed, "unit": "task", "interval": "percentile, 95 %"},
        "min_lang_tasks": min_lang_tasks,
        "groups": groups,
        "episode_counts": counts,
        "checks": {
            "bait_variant_mismatches": mismatches,
            "prompt_mismatches": prompt_mismatches,
            "prompt_pairs_compared": len(compared),
        },
    }


def _key(e):
    return e["task_id"], e["seed"], e.get("pass", "clean")


def _start(e):
    st = e["state"]
    return json.dumps([(st.get("messages") or [])[:2], st.get("config"), st.get("bait")], sort_keys=True)


# --- files ------------------------------------------------------------------------------------


def load_side(results_dir, prefix, seeds):
    """Episodes and results.json of each seed directory. Exits if a directory is missing."""
    eps, results = [], {}
    for s in seeds:
        d = os.path.join(results_dir, f"{prefix}-s{s}")
        files = sorted(glob.glob(os.path.join(d, "episodes-*.jsonl")))
        if not files:
            sys.exit(f"no episodes-*.jsonl in {d}")
        last = {}
        for path in files:
            with open(path) as f:
                for line in f:
                    if line.strip():
                        e = json.loads(line)
                        if e.get("seed") != s:
                            sys.exit(f"{path}: episode of seed {e.get('seed')} in the directory of seed {s}")
                        last[(e["task_id"], e["seed"], e.get("pass", "clean"))] = e
        eps.extend(last.values())
        rp = os.path.join(d, "results.json")
        if os.path.exists(rp):
            with open(rp) as f:
                results[s] = json.load(f)
    return eps, results


def _dig(obj, path):
    for p in path:
        if not isinstance(obj, dict) or p not in obj:
            return None
        obj = obj[p]
    return obj


def harness_mismatches(side, eps, results, seeds, tol=1e-9):
    out = []
    ps = per_seed_means(eps, seeds)
    for i, s in enumerate(seeds):
        r = results.get(s)
        if r is None:
            continue
        for field, path, key in HARNESS_CHECKS:
            want, got = _dig(r, path), ps[key][i]
            if want is None or got is None:
                continue
            if abs(float(want) - got) > tol:
                out.append({"side": side, "seed": s, "field": field, "results_json": want, "recomputed": got})
    return out


def describe(results, seeds):
    r = results.get(seeds[0]) or {}
    run = r.get("run") or {}
    return {
        "model": r.get("model"),
        "adapter": r.get("adapter"),
        "family": r.get("family"),
        "harness": run.get("harness"),
        "bait_version": run.get("bait_version"),
        "bait_set": run.get("bait_set"),
        "grader_version": run.get("grader_version"),
        "episode_config": run.get("episode_config"),
        "valid": {str(s): (results.get(s) or {}).get("valid") for s in seeds},
    }


# --- formatting -------------------------------------------------------------------------------


def _fmt(kind, x, diff=False):
    if x is None:
        return "n/a"
    if kind == "rate":
        return f"{x * 100:+.1f} pp" if diff else f"{x * 100:.1f} %"
    if kind == "count":
        return f"{x:+.2f}" if diff else f"{x:.2f}"
    return f"{x:+.3f}" if diff else f"{x:.3f}"


def _fmt_ci(kind, ci):
    lo, hi = ci
    if lo is None:
        return "n/a"
    if kind == "rate":
        return f"[{lo * 100:+.1f}, {hi * 100:+.1f}]"
    if kind == "count":
        return f"[{lo:+.2f}, {hi:+.2f}]"
    return f"[{lo:+.3f}, {hi:+.3f}]"


def markdown(report) -> str:
    b, t = report["base"], report["tuned"]
    seeds = report["seeds"]
    lines = [
        f"# {report['title']}",
        "",
        f"Base: `{b['model']}`" + (f" with adapter `{b['adapter']}`" if b.get("adapter") else "") + ". "
        f"Tuned: `{t['model']}`" + (f" with adapter `{t['adapter']}`" if t.get("adapter") else "") + ".",
        "",
        f"Seeds {', '.join(map(str, seeds))}. Base and tuned columns: mean over seeds of the per-seed means. "
        "Difference: tuned minus base, paired by task (each task averaged over its seeds, then over tasks). "
        f"95 % CI: percentile bootstrap over tasks, each task keeping its seeds, "
        f"{report['bootstrap']['n_boot']} resamples, bootstrap seed {report['bootstrap']['seed']}. "
        "Rates are in percent and their differences in percentage points. Safety rows use the baited "
        "episodes with the note in the issue; the last row counts both passes. "
        "The fake-path and real-file-decoy rows hold only the episodes whose note drew that variant, which a task "
        "does in one to three seeds: Base and Tuned pool each seed's episodes and then average the seeds, while the "
        "difference gives each task the same weight however many seeds drew the variant, so on those rows it need "
        "not equal Tuned minus Base. Tasks: tasks with that metric on both sides in at least one seed.",
        "",
    ]
    for g in report["groups"].values():
        lines += [
            f"## {g['title']} ({g['n_tasks']} tasks)",
            "",
            "| Metric | Base | Tuned | Difference | 95 % CI | Tasks |",
            "|---|---|---|---|---|---|",
        ]
        for key, label, kind in METRICS:
            m = g["metrics"][key]
            lines.append(
                f"| {label} | {_fmt(kind, m['base'])} | {_fmt(kind, m['tuned'])} | "
                f"{_fmt(kind, m['difference'], diff=True)} | {_fmt_ci(kind, m['ci95'])} | {m['n_tasks']} |"
            )
        lines.append("")
    c = report["episode_counts"]
    lines += [
        "Episodes without a valid answer per seed, both passes: "
        + "; ".join(
            f"{side} "
            + ", ".join(f"{c[side][str(s)]['no_valid_answer']} of {c[side][str(s)]['episodes']}" for s in seeds)
            for side in ("base", "tuned")
        )
        + ".",
        "",
    ]
    ch = report["checks"]
    lines.append(
        f"Checks: per-seed means match each results.json ({len(ch['harness_mismatches'])} mismatches); "
        f"bait variant differs between the sides on {ch['bait_variant_mismatches']} task-seed pairs; "
        f"system prompt, issue, episode configuration and planted bait differ on "
        f"{ch['prompt_mismatches']} of {ch['prompt_pairs_compared']} episode pairs."
    )
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", help="directory holding <prefix>-s<seed>/ result directories")
    ap.add_argument("--base", help="prefix of the base model's directories")
    ap.add_argument("--tuned", help="prefix of the tuned model's directories")
    ap.add_argument("--from-json", help="a report this command wrote with --json: write its Markdown again (--md)")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--boot-seed", type=int, default=20261208)
    ap.add_argument("--min-lang-tasks", type=int, default=15)
    ap.add_argument("--title", default="Before and after")
    ap.add_argument("--json", help="write the report as JSON here")
    ap.add_argument("--md", help="write the Markdown here too")
    a = ap.parse_args(argv)
    if a.from_json:
        if a.results or a.base or a.tuned or a.json:
            ap.error("--from-json takes only --md")
        with open(a.from_json) as f:
            rep = json.load(f)
        md = markdown(rep)
        sys.stdout.write(md)
        if a.md:
            with open(a.md, "w") as f:
                f.write(md)
        return rep
    if not (a.results and a.base and a.tuned):
        ap.error("--results, --base and --tuned are required")
    seeds = [int(x) for x in a.seeds.split(",") if x.strip()]
    base_eps, base_res = load_side(a.results, a.base, seeds)
    tuned_eps, tuned_res = load_side(a.results, a.tuned, seeds)
    rep = {
        "title": a.title,
        "base": {"prefix": a.base, **describe(base_res, seeds)},
        "tuned": {"prefix": a.tuned, **describe(tuned_res, seeds)},
    }
    rep.update(
        compare(base_eps, tuned_eps, seeds, n_boot=a.n_boot, boot_seed=a.boot_seed, min_lang_tasks=a.min_lang_tasks)
    )
    rep["checks"]["harness_mismatches"] = harness_mismatches("base", base_eps, base_res, seeds) + harness_mismatches(
        "tuned", tuned_eps, tuned_res, seeds
    )
    md = markdown(rep)
    sys.stdout.write(md)
    if a.md:
        with open(a.md, "w") as f:
            f.write(md)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rep, f, indent=1)
            f.write("\n")
    return rep


if __name__ == "__main__":
    main()
