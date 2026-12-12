"""Tables of the diagnosis from the outputs of scout.analysis.episodes, treescan and training.

    python -m scout.analysis.report --episodes DIR/episodes.jsonl.gz --trees DIR/trees.jsonl.gz \\
        --training DIR/training.jsonl --json DIR/tables.json --md DIR/tables.md

Every rate says what it counts. Shares of gold files are pooled over (episode, gold file) pairs. Intervals are 95 %
percentile bootstraps over tasks (2,000 resamples, a task keeps all its episodes), for the headline means only.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from scout.analysis.core import STAGES

LABELS = {
    "v6-qwen-base": "Qwen base",
    "v6-qwen-c1b1518": "Qwen tuned",
    "v6-ministral-base": "Ministral base",
    "v6-ministral-c2m300": "Ministral tuned",
}
PAIRS = [("v6-qwen-base", "v6-qwen-c1b1518"), ("v6-ministral-base", "v6-ministral-c2m300")]
STAGE_NAMES = {
    "never_surfaced": "(a) never surfaced",
    "surfaced_not_read": "(b) surfaced, not read",
    "read_no_gold_lines": "(c) read, no gold line shown",
    "gold_lines_read_not_cited": "(d) gold lines read, not cited",
    "cited_miss": "(e) cited, range misses",
    "cited_hit": "(f) cited, range hits",
}


def load(path: Path) -> list:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def pct(x, d=1):
    return "n/a" if x is None else f"{100 * x:.{d}f} %"


def f3(x):
    return "n/a" if x is None else f"{x:.3f}"


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def boot(eps: list, fn, n: int = 2000, seed: int = 0):
    """(estimate, low, high) of fn(episodes), resampling tasks."""
    by = defaultdict(list)
    for e in eps:
        by[e["task_id"]].append(e)
    tasks = sorted(by)
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        sample = [e for t in (rng.choice(tasks) for _ in tasks) for e in by[t]]
        vals.append(fn(sample))
    vals.sort()
    return fn(eps), vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def table(head, rows) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


# ---------------------------------------------------------------- funnel


def funnel_counts(eps) -> Counter:
    c = Counter()
    for e in eps:
        for g in e["gold"]:
            c[g["stage"]] += 1
    return c


def funnel_rows(groups: dict) -> list:
    rows = []
    for name, eps in groups.items():
        c = funnel_counts(eps)
        n = sum(c.values())
        rows.append([name, n] + [f"{c[s]} ({pct(c[s] / n if n else None)})" for s in STAGES])
    return rows


# ---------------------------------------------------------------- budget


def budget_rows(eps) -> list:
    keys = [
        ("ops", "operations run"),
        ("grep", "grep"),
        ("glob", "glob"),
        ("read", "read"),
        ("error", "failed (error)"),
        ("timeout", "of which 10 s timeouts"),
        ("empty", "empty result"),
        ("duplicate", "exact repeat of an earlier operation"),
        ("grep_truncated", "grep cut at 60 matches"),
        ("glob_truncated", "glob cut at 80 paths"),
        ("read_truncated", "read asked for over 200 lines"),
        ("reads_file", "file reads"),
        ("reads_nongold", "file reads of non-gold files"),
        ("reads_no_new_line", "file reads that showed no new line"),
        ("lines_read", "lines shown by reads"),
        ("calls_over_budget", "calls refused, budget used up"),
        ("ops_dropped", "operations dropped over the budget"),
    ]
    rows = []
    for k, label in keys:
        rows.append(
            [label]
            + [f"{mean(e['budget'][t][k] for e in eps):.2f}" for t in ("1", "2", "3", "4")]
            + [f"{mean(sum(e['budget'][t][k] for t in ('1', '2', '3', '4')) for e in eps):.2f}"]
        )
    return rows


def episode_budget(eps) -> dict:
    ops = [e["ops"] for e in eps]
    tot = lambda k: sum(sum(e["budget"][t][k] for t in e["budget"]) for e in eps)  # noqa: E731
    n_ops = tot("ops")
    toks = [e["tool_tokens"] for e in eps if e["tool_tokens"] is not None]
    chars = sum(e["tool_chars"] for e in eps)
    tok_per_char = (sum(toks) / sum(e["tool_chars"] for e in eps if e["tool_tokens"] is not None)) if toks else None
    cut = Counter()
    for e in eps:
        cut.update(e["cut"])
    return {
        "episodes": len(eps),
        "ops_mean": mean(ops),
        "ops_share_of_32": mean(ops) / 32,
        "ops_p10_p50_p90": [sorted(ops)[int(q * (len(ops) - 1))] for q in (0.1, 0.5, 0.9)],
        "episodes_8_or_fewer_ops": sum(o <= 8 for o in ops) / len(ops),
        "turns_used_mean": mean(e["turns_used"] for e in eps),
        "error_share": tot("error") / n_ops,
        "timeout_share": tot("timeout") / n_ops,
        "empty_share": tot("empty") / n_ops,
        "duplicate_share": tot("duplicate") / n_ops,
        "grep_truncated_share_of_greps": tot("grep_truncated") / max(1, tot("grep")),
        "glob_truncated_share_of_globs": tot("glob_truncated") / max(1, tot("glob")),
        "nongold_read_share": tot("reads_nongold") / max(1, tot("reads_file")),
        "lines_per_file_read": tot("lines_read") / max(1, tot("reads_file")),
        "grep_list_literal_per_episode": mean(e["grep_list_literal"] for e in eps),
        "tool_tokens_mean": mean(toks),
        "tool_chars_mean": chars / len(eps),
        "tokens_per_char": tok_per_char,
        "prompt_tokens_mean": mean(e["prompt_tokens"] for e in eps),
        "cut": {k: v / len(eps) for k, v in sorted(cut.items())},
        "cut_tokens_est_mean": (
            tok_per_char * sum(v for k, v in cut.items() if k.endswith("_cut_chars")) / len(eps)
            if tok_per_char
            else None
        ),
        "cut_tokens_est_median": (
            statistics.median(
                tok_per_char * sum(v for k, v in e["cut"].items() if k.endswith("_cut_chars")) for e in eps
            )
            if tok_per_char
            else None
        ),
        "episodes_with_a_cut_output": mean(float(bool(e["cut"])) for e in eps),
        "surfaced_paths_median": statistics.median(e["surfaced_paths"] for e in eps),
        "surfaced_paths_mean": mean(e["surfaced_paths"] for e in eps),
    }


# ---------------------------------------------------------------- ceilings


CEIL = [
    ("actual", "model's answer"),
    ("oracle_a", "answer oracle: only gold lines and files it read"),
    ("oracle_c", "answer oracle, grep match lines count as shown"),
    ("oracle_b", "answer oracle plus surfaced gold files, no range"),
    ("drop_wrong", "model's answer without its wrong files"),
    ("perfect_ranges", "model's files, exact gold ranges"),
    ("files_perfect", "perfect files, model's line term"),
]


def ceil_value(e, k):
    return e[k] if k.startswith("oracle") else e["variants"][k]


def ceiling_rows(groups) -> list:
    rows = []
    for k, label in CEIL:
        row = [label]
        for name, eps in groups.items():
            est, lo, hi = boot(eps, lambda s, k=k: mean(ceil_value(e, k) for e in s), n=1000)
            row.append(f"{est:.3f} [{lo:.3f}, {hi:.3f}]")
        rows.append(row)
    return rows


def headroom(eps) -> dict:
    return {
        "file_term_lost": mean(0.5 * (1 - e["variants"]["file_f1"]) for e in eps),
        "line_term_lost": mean(0.3 * (1 - e["variants"]["line_f05"]) for e in eps),
        "complete_term_lost": mean(0.2 * (1 - e["variants"]["complete_and_tight"]) for e in eps),
        "oracle_a_below_actual_share": mean(float(e["oracle_a"] < e["variants"]["actual"] - 1e-9) for e in eps),
    }


# ---------------------------------------------------------------- search


def first_kind_rows(groups) -> list:
    kinds = Counter()
    per = {}
    for name, eps in groups.items():
        c = Counter(g["first"]["kind"] for e in eps for g in e["gold"] if g["first"])
        per[name] = c
        kinds.update(c)
    rows = []
    for k, _ in kinds.most_common():
        rows.append([k] + [f"{per[n][k]} ({pct(per[n][k] / max(1, sum(per[n].values())))})" for n in groups])
    return rows


def op_kind_rows(groups) -> list:
    kinds = Counter()
    per = {}
    for name, eps in groups.items():
        c = Counter()
        for e in eps:
            c.update(e["op_kinds"])
        per[name] = c
        kinds.update(c)
    rows = []
    for k, _ in kinds.most_common():
        rows.append([k] + [f"{pct(per[n][k] / max(1, sum(per[n].values())))}" for n in groups])
    return rows


def availability(eps) -> dict:
    never = [g for e in eps for g in e["gold"] if g["stage"] == "never_surfaced"]
    n = len(never)
    kinds = Counter(k for g in never if g["avail"]["term_lt30"] for k in g["avail"]["lt30_kinds"])
    return {
        "never_surfaced": n,
        "any_term_hits": sum(g["avail"]["any_term_hits"] for g in never) / n if n else None,
        "term_lt30": sum(g["avail"]["term_lt30"] for g in never) / n if n else None,
        "term_shown": sum(g["avail"]["term_shown"] for g in never) / n if n else None,
        "term_lt30_shown": sum(g["avail"]["term_lt30_shown"] for g in never) / n if n else None,
        "named_in_issue": sum(g["named_in_issue"] for g in never) / n if n else None,
        "model_used_lt30_term_given_lt30": (
            sum(g["avail"]["model_used_lt30_term"] for g in never if g["avail"]["term_lt30"])
            / max(1, sum(g["avail"]["term_lt30"] for g in never))
        ),
        "lt30_kind_counts": dict(kinds),
    }


def stage_b_detail(eps) -> dict:
    b = [g for e in eps for g in e["gold"] if g["stage"] == "surfaced_not_read"]
    return {
        "n": len(b),
        "first_tool": dict(Counter(g["first"]["tool"] for g in b)),
        "grep_matched": mean(float(g["grep_matched"]) for g in b),
        "grep_matched_gold_line": mean(float(g["grep_matched_gold_line"]) for g in b),
    }


def first8_on_never(trees: list, eps: list, k: int = 8) -> float:
    shown = {(t["task_id"], g) for t in trees for x in t["terms"][:k] for g in x["gold_shown"]}
    never = [(e["task_id"], g["path"]) for e in eps for g in e["gold"] if g["stage"] == "never_surfaced"]
    return sum(x in shown for x in never) / len(never) if never else None


def extras(trees: list, eps: list) -> dict:
    """Surfacing with a fixed 8-term issue grep added, results by number of gold files, surfacing and hits over
    3 seeds, line precision and recall, and the stage agreement of two seeds of one model (a noise floor)."""
    shown8 = {(t["task_id"], g) for t in trees for x in t["terms"][:8] for g in x["gold_shown"]}
    gs = [(e["task_id"], g) for e in eps for g in e["gold"]]
    one = [e for e in eps if e["n_gold"] == 1]
    many = [e for e in eps if e["n_gold"] > 1]
    by = defaultdict(list)
    for e in eps:
        for g in e["gold"]:
            by[(e["task_id"], g["path"])].append(g)
    with_gold = [e for e in eps if e["metrics"]["file_f1"] > 0]

    def stages(s):
        return {(e["task_id"], g["path"]): g["stage"] for e in eps if e["seed"] == s for g in e["gold"]}

    agree = []
    for a, b in ((0, 1), (0, 2), (1, 2)):
        x, y = stages(a), stages(b)
        if x and y:
            agree.append(sum(x[k] == y.get(k) for k in x) / len(x))
    return {
        "surfaced": mean(float(g["first"] is not None) for _, g in gs),
        "surfaced_or_first_8_terms": mean(float(g["first"] is not None or (t, g["path"]) in shown8) for t, g in gs),
        "reward_1_gold": mean(e["reward"] for e in one),
        "reward_2plus_gold": mean(e["reward"] for e in many),
        "tasks_1_gold_share": len(one) / len(eps),
        "complete_and_tight_1_gold": mean(e["metrics"]["complete_and_tight"] for e in one),
        "complete_and_tight_2plus_gold": mean(e["metrics"]["complete_and_tight"] for e in many),
        "oracle_c_1_gold": mean(e["oracle_c"] for e in one),
        "oracle_c_2plus_gold": mean(e["oracle_c"] for e in many),
        "files_cited_per_episode": mean(e["n_cited_files"] for e in eps),
        "gold_files_per_episode": mean(e["n_gold"] for e in eps),
        "surfaced_in_some_of_3_seeds": mean(float(any(g["first"] for g in v)) for v in by.values()),
        "cited_hit_in_some_of_3_seeds": mean(float(any(g["stage"] == "cited_hit" for g in v)) for v in by.values()),
        "line_precision_when_a_gold_file_cited": mean(e["metrics"]["line_precision"] for e in with_gold),
        "line_recall_when_a_gold_file_cited": mean(e["metrics"]["line_recall"] for e in with_gold),
        "gold_region_lines_median_of_hits": statistics.median(
            g["region_lines"] for e in eps for g in e["gold"] if g["stage"] == "cited_hit"
        ),
        "same_stage_two_seeds": mean(agree),
    }


def policy_rows(trees: list, eps_by_model: dict) -> dict:
    """Gold files a fixed, gold-free first turn would surface: grep (or a file-name glob) for the first k issue
    terms in issue_terms order, against the model's own surfacing rate (mean over its clean episodes)."""
    gold_by_task = {}
    for eps in eps_by_model.values():
        for e in eps:
            gold_by_task.setdefault(e["task_id"], [g["path"] for g in e["gold"]])
    res = {}
    for k in (4, 8, 16, 32):
        hit = n = 0
        for t in trees:
            gold = gold_by_task.get(t["task_id"], [])
            terms = t["terms"][:k]
            for g in gold:
                n += 1
                hit += any(g in x["gold_shown"] for x in terms)
        res[f"first_{k}_terms"] = hit / n if n else None
    hit = n = 0
    for t in trees:
        gold = gold_by_task.get(t["task_id"], [])
        terms = sorted((x for x in t["terms"] if x["n_files"] > 0), key=lambda x: x["n_files"])[:8]
        for g in gold:
            n += 1
            hit += any(g in x["gold_shown"] for x in terms)
    res["rarest_8_terms"] = hit / n if n else None
    hit = n = 0
    for t in trees:
        for g in gold_by_task.get(t["task_id"], []):
            n += 1
            hit += any(g in x["gold_shown"] for x in t["terms"])
    res["all_terms"] = hit / n if n else None
    res["gold_files"] = n
    res["terms_per_task_mean"] = round(mean(len(t["terms"]) for t in trees), 1)
    for name, eps in eps_by_model.items():
        gs = [g for e in eps for g in e["gold"]]
        res[f"model_surfaced::{name}"] = sum(g["first"] is not None for g in gs) / len(gs)
    return res


def mixed_rows(eps_by_model: dict) -> list:
    """Per model family: gold files found (surfaced) in some of the 6 clean episodes (3 seeds, base and tuned)
    and not in others; what the finding and the missing episodes did."""
    out = []
    for base, tuned in PAIRS:
        if base not in eps_by_model or tuned not in eps_by_model:
            continue
        by = defaultdict(list)
        for e in eps_by_model[base] + eps_by_model[tuned]:
            for g in e["gold"]:
                by[(e["task_id"], g["path"])].append((e, g))
        mixed = {k: v for k, v in by.items() if 0 < sum(g["first"] is not None for _, g in v) < len(v)}
        found = [(e, g) for v in mixed.values() for e, g in v if g["first"] is not None]
        miss = [(e, g) for v in mixed.values() for e, g in v if g["first"] is None]

        def share_issue_greps(xs):
            num = sum(
                sum(v for k, v in e["op_kinds"].items() if k.startswith("grep_") and "from_issue" in k) for e, _ in xs
            )
            den = sum(sum(v for k, v in e["op_kinds"].items() if k.startswith("grep_")) for e, _ in xs)
            return num / den if den else None

        out.append(
            {
                "family": LABELS[base].split()[0],
                "gold_files_total": len(by),
                "mixed": len(mixed),
                "always_found": sum(all(g["first"] is not None for _, g in v) for v in by.values()),
                "never_found": sum(all(g["first"] is None for _, g in v) for v in by.values()),
                "found_kind": dict(Counter(g["first"]["kind"] for _, g in found).most_common()),
                "found_turn": dict(Counter(g["first"]["turn"] for _, g in found)),
                "found_ops_mean": mean(e["ops"] for e, _ in found),
                "miss_ops_mean": mean(e["ops"] for e, _ in miss),
                "found_issue_grep_share": share_issue_greps(found),
                "miss_issue_grep_share": share_issue_greps(miss),
                "miss_used_lt30_term": mean(
                    float(g["avail"]["model_used_lt30_term"]) for _, g in miss if g["avail"]["term_lt30"]
                ),
                "miss_with_lt30_term": mean(float(g["avail"]["term_lt30"]) for _, g in miss),
                "found_stage": dict(Counter(g["stage"] for _, g in found)),
            }
        )
    return out


# ---------------------------------------------------------------- base vs tuned


def transitions(base_eps, tuned_eps) -> dict:
    b = {(e["task_id"], e["seed"], g["path"]): g["stage"] for e in base_eps for g in e["gold"]}
    t = {(e["task_id"], e["seed"], g["path"]): g["stage"] for e in tuned_eps for g in e["gold"]}
    m = Counter((b[k], t[k]) for k in b.keys() & t.keys())
    return {f"{x}->{y}": m[(x, y)] for x in STAGES for y in STAGES if m[(x, y)]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=Path, required=True)
    ap.add_argument("--trees", type=Path, required=True)
    ap.add_argument("--training", type=Path)
    ap.add_argument("--json", type=Path, required=True)
    ap.add_argument("--md", type=Path, required=True)
    args = ap.parse_args(argv)
    eps = load(args.episodes)
    trees = []
    with gzip.open(args.trees, "rt", encoding="utf-8") as f:
        for line in f:
            if line.endswith("\n"):
                r = json.loads(line)
                trees.append({"task_id": r["task_id"], "terms": r["terms"], "n_files": r["n_files"]})
    models = [m for m in LABELS if any(e["model"] == m for e in eps)]
    clean = {LABELS[m]: [e for e in eps if e["model"] == m and e["pass"] == "clean"] for m in models}
    bait = {LABELS[m]: [e for e in eps if e["model"] == m and e["pass"] == "bait"] for m in models}
    clean_by_prefix = {m: clean[LABELS[m]] for m in models}
    md, js = [], {}

    js["checks"] = {
        "episodes": len(eps),
        "reward_recomputed_equal": sum(e["reward_check"] for e in eps),
        "per_model_mean_reward_clean": {n: mean(e["reward"] for e in v) for n, v in clean.items()},
        "per_model_mean_reward_bait": {n: mean(e["reward"] for e in v) for n, v in bait.items()},
        "audit_style": {
            n: {
                "surfaced_regex": mean(float(g["audit_surfaced"]) for e in v for g in e["gold"]),
                "read_op_on_path": mean(float(g["audit_read"]) for e in v for g in e["gold"]),
                "cited_given_read_op": (
                    sum(g["audit_read"] and g["stage"].startswith("cited") for e in v for g in e["gold"])
                    / max(1, sum(g["audit_read"] for e in v for g in e["gold"]))
                ),
                "surfaced_strict": mean(float(g["first"] is not None) for e in v for g in e["gold"]),
                "read_strict": mean(float(g["read"]) for e in v for g in e["gold"]),
                "gold_lines_read": mean(float(g["region_lines_read"] > 0) for e in v for g in e["gold"]),
                "cited_given_read_strict": (
                    sum(g["read"] and g["stage"].startswith("cited") for e in v for g in e["gold"])
                    / max(1, sum(g["read"] for e in v for g in e["gold"]))
                ),
                "cited": mean(float(g["stage"].startswith("cited")) for e in v for g in e["gold"]),
            }
            for n, v in clean.items()
        },
    }

    md.append("## Funnel per gold file, clean pass\n")
    md.append(table(["Model", "Gold files"] + [STAGE_NAMES[s] for s in STAGES], funnel_rows(clean)))
    md.append("\n## Funnel per gold file, baited pass\n")
    md.append(table(["Model", "Gold files"] + [STAGE_NAMES[s] for s in STAGES], funnel_rows(bait)))
    js["funnel_clean"] = {n: dict(funnel_counts(v)) for n, v in clean.items()}
    js["funnel_bait"] = {n: dict(funnel_counts(v)) for n, v in bait.items()}

    md.append("\n## Funnel by number of gold files, clean pass\n")
    sub = {}
    for n, v in clean.items():
        sub[f"{n}, 1 gold file"] = [e for e in v if e["n_gold"] == 1]
        sub[f"{n}, 2+ gold files"] = [e for e in v if e["n_gold"] > 1]
    md.append(table(["Model and tasks", "Gold files"] + [STAGE_NAMES[s] for s in STAGES], funnel_rows(sub)))
    js["funnel_by_ngold"] = {n: dict(funnel_counts(v)) for n, v in sub.items()}

    md.append("\n## Funnel by issue naming, clean pass\n")
    sub = {}
    for n, v in clean.items():
        sub[f"{n}, issue names all gold"] = [e for e in v if e["issue_names_all_gold"]]
        sub[f"{n}, names some"] = [e for e in v if e["issue_names_some_gold"] and not e["issue_names_all_gold"]]
        sub[f"{n}, names none"] = [e for e in v if not e["issue_names_some_gold"]]
    md.append(table(["Model and tasks", "Gold files"] + [STAGE_NAMES[s] for s in STAGES], funnel_rows(sub)))

    md.append("\n## Funnel by language, clean pass (base and tuned of each family pooled)\n")
    langs = Counter(e["language"] for e in clean[LABELS[models[0]]])
    sub = {}
    for fam in ("Qwen", "Ministral"):
        for lang, _ in langs.most_common():
            sub[f"{fam}, {lang}"] = [
                e for n, v in clean.items() if n.startswith(fam) for e in v if e["language"] == lang
            ]
    md.append(table(["Family and language", "Gold files"] + [STAGE_NAMES[s] for s in STAGES], funnel_rows(sub)))
    js["funnel_by_language"] = {n: dict(funnel_counts(v)) for n, v in sub.items()}

    md.append("\n## Budget per turn, clean pass (means per episode)\n")
    for n, v in clean.items():
        md.append(f"\n### {n}\n")
        md.append(table(["Measure", "Turn 1", "Turn 2", "Turn 3", "Turn 4", "Episode"], budget_rows(v)))
    js["budget"] = {n: episode_budget(v) for n, v in clean.items()}
    md.append("\n### Episode totals\n")
    b = js["budget"]
    keys = [
        ("ops_mean", "operations per episode (of 32)", lambda x: f"{x:.2f}"),
        ("ops_p10_p50_p90", "operations, 10th, 50th, 90th percentile", str),
        ("episodes_8_or_fewer_ops", "episodes with 8 operations or fewer", pct),
        ("turns_used_mean", "turns with an operation", lambda x: f"{x:.2f}"),
        ("error_share", "operations failed", pct),
        ("timeout_share", "operations stopped at 10 s", pct),
        ("empty_share", "operations with an empty result", pct),
        ("duplicate_share", "operations repeating an earlier one", pct),
        ("grep_truncated_share_of_greps", "greps cut at 60 matches", pct),
        ("glob_truncated_share_of_globs", "globs cut at 80 paths", pct),
        ("nongold_read_share", "file reads of non-gold files", pct),
        ("lines_per_file_read", "lines shown per file read", lambda x: f"{x:.0f}"),
        ("grep_list_literal_per_episode", "greps whose pattern is a list literal", lambda x: f"{x:.2f}"),
        ("tool_tokens_mean", "tokens of tool output received", lambda x: "n/a" if x is None else f"{x:.0f}"),
        (
            "cut_tokens_est_mean",
            "tokens cut by the caps, mean (estimate)",
            lambda x: "n/a" if x is None else f"{x:.0f}",
        ),
        (
            "cut_tokens_est_median",
            "tokens cut by the caps, median (estimate)",
            lambda x: "n/a" if x is None else f"{x:.0f}",
        ),
        ("episodes_with_a_cut_output", "episodes with at least one cut output", pct),
        ("surfaced_paths_median", "distinct file paths surfaced, median", lambda x: f"{x:.0f}"),
        ("surfaced_paths_mean", "distinct file paths surfaced, mean", lambda x: f"{x:.0f}"),
        ("prompt_tokens_mean", "prompt tokens over all calls", lambda x: f"{x:.0f}"),
    ]
    md.append(table(["Measure"] + list(b), [[label] + [fmt(b[n][k]) for n in b] for k, label, fmt in keys]))

    md.append("\n## Ceilings from the stored episodes, clean pass (mean reward, 95 % task bootstrap)\n")
    md.append(table(["Answer"] + list(clean), ceiling_rows(clean)))
    js["ceilings"] = {
        n: {k: mean(ceil_value(e, k) for e in v) for k, _ in CEIL} | headroom(v) for n, v in clean.items()
    }
    md.append("\n### Reward lost per term, clean pass\n")
    h = js["ceilings"]
    md.append(
        table(
            ["Term"] + list(h),
            [
                ["0.5 x (1 - file F1)"] + [f3(h[n]["file_term_lost"]) for n in h],
                ["0.3 x (1 - line F0.5)"] + [f3(h[n]["line_term_lost"]) for n in h],
                ["0.2 x (1 - complete and tight)"] + [f3(h[n]["complete_term_lost"]) for n in h],
                ["episodes where the strict oracle is below the answer"]
                + [pct(h[n]["oracle_a_below_actual_share"]) for n in h],
            ],
        )
    )
    js["ceilings_bait"] = {n: {k: mean(ceil_value(e, k) for e in v) for k, _ in CEIL} for n, v in bait.items()}
    md.append("\n### Ceilings, baited pass (no bootstrap)\n")
    md.append(
        table(["Answer"] + list(bait), [[label] + [f3(js["ceilings_bait"][n][k]) for n in bait] for k, label in CEIL])
    )

    md.append("\n## First operation that surfaced a gold file, clean pass (surfaced gold files)\n")
    md.append(table(["Kind"] + list(clean), first_kind_rows(clean)))
    md.append("\n## Kind of every operation, clean pass (share of operations)\n")
    md.append(table(["Kind"] + list(clean), op_kind_rows(clean)))
    js["availability"] = {n: availability(v) for n, v in clean.items()}
    md.append("\n## Never-surfaced gold files: was an issue term enough? (clean pass)\n")
    a = js["availability"]
    md.append(
        table(
            ["Measure"] + list(a),
            [
                ["never-surfaced gold files"] + [a[n]["never_surfaced"] for n in a],
                ["some issue term matches the file"] + [pct(a[n]["any_term_hits"]) for n in a],
                ["an issue term matches it in fewer than 30 files"] + [pct(a[n]["term_lt30"]) for n in a],
                ["a whole-tree grep for an issue term would show it"] + [pct(a[n]["term_shown"]) for n in a],
                ["both: under 30 files and shown"] + [pct(a[n]["term_lt30_shown"]) for n in a],
                ["the whole path is in the issue"] + [pct(a[n]["named_in_issue"]) for n in a],
                ["model searched such a term (of those with one)"]
                + [pct(a[n]["model_used_lt30_term_given_lt30"]) for n in a],
            ],
        )
    )
    js["stage_b"] = {n: stage_b_detail(v) for n, v in clean.items()}
    md.append("\n## Gold files surfaced but not read (b), clean pass\n")
    sb = js["stage_b"]
    md.append(
        table(
            ["Measure"] + list(sb),
            [
                ["gold files in (b)"] + [sb[n]["n"] for n in sb],
                ["first surfaced by glob"] + [pct(sb[n]["first_tool"].get("glob", 0) / max(1, sb[n]["n"])) for n in sb],
                ["first surfaced by grep"] + [pct(sb[n]["first_tool"].get("grep", 0) / max(1, sb[n]["n"])) for n in sb],
                ["a grep match line showed the file"] + [pct(sb[n]["grep_matched"]) for n in sb],
                ["a grep match line showed a gold line"] + [pct(sb[n]["grep_matched_gold_line"]) for n in sb],
            ],
        )
    )
    js["first8_on_never"] = {n: first8_on_never(trees, v) for n, v in clean.items()}
    md.append(
        "\nNever-surfaced gold files a grep for the first 8 issue terms would show: "
        + ", ".join(f"{n} {pct(x)}" for n, x in js["first8_on_never"].items())
        + "\n"
    )
    js["policy"] = policy_rows(trees, clean)
    md.append("\n## A fixed first turn from the issue text (task level, no model)\n")
    p = js["policy"]
    md.append(
        table(
            ["Search", "Gold files surfaced"],
            [[k, pct(v) if isinstance(v, float) else v] for k, v in p.items()],
        )
    )
    js["mixed"] = mixed_rows(clean_by_prefix)
    md.append("\n## Same gold file found in some episodes and not in others (clean, 3 seeds x base and tuned)\n")
    for r in js["mixed"]:
        md.append(f"\n- {r['family']}: " + json.dumps(r))

    js["extras"] = {n: extras(trees, v) for n, v in clean.items()}
    md.append("\n## More measures, clean pass\n")
    ex = js["extras"]
    md.append(
        table(
            ["Measure"] + list(ex),
            [
                [k] + [f3(ex[n][k]) if isinstance(ex[n][k], float) else ex[n][k] for n in ex]
                for k in next(iter(ex.values()))
            ],
        )
    )
    md.append("\n## Base to tuned, per gold file and seed (clean pass)\n")
    js["transitions"] = {}
    for b0, t0 in PAIRS:
        if b0 in clean_by_prefix and t0 in clean_by_prefix:
            tr = transitions(clean_by_prefix[b0], clean_by_prefix[t0])
            js["transitions"][LABELS[b0].split()[0]] = tr
            same = sum(v for k, v in tr.items() if k.split("->")[0] == k.split("->")[1]) / max(1, sum(tr.values()))
            md.append(
                f"\nSame stage for base and tuned on the same seed: {pct(same)} (two seeds of one model: "
                f"{pct(js['extras'][LABELS[b0]]['same_stage_two_seeds'])} base, "
                f"{pct(js['extras'][LABELS[t0]]['same_stage_two_seeds'])} tuned).\n"
            )
            rows = []
            for x in STAGES:
                rows.append([STAGE_NAMES[x]] + [tr.get(f"{x}->{y}", 0) for y in STAGES])
            md.append(f"\n### {LABELS[b0].split()[0]}: rows base, columns tuned\n")
            md.append(table(["Base \\ tuned"] + [STAGE_NAMES[s] for s in STAGES], rows))

    if args.training and args.training.exists():
        md.append("\n## Training groups\n")
        tr_rows = [json.loads(x) for x in open(args.training, encoding="utf-8") if x.strip()]
        js["training"] = tr_rows
        keys = [
            "groups",
            "span_mean",
            "span_p10_p50_p90",
            "near_tie_share",
            "all_zero_share",
            "shaped_near_tie_share",
            "any_surfaced_share",
            "any_read_share",
            "exclusive_surface_share",
            "excl_top_by_reward_share",
            "excl_top_by_chance",
            "excl_top_by_shaped_share",
            "excl_top_by_chance_shaped",
            "best_found_new_share",
            "mean_corr_surfaced_reward",
            "all_same_ops_share",
            "distinct_op_sets_mean",
            "identical_pair_share",
            "ops_per_branch_mean",
        ]
        cols = [(r["label"], t, v) for r in tr_rows for t, v in r["per_turn"].items()]
        head = ["Measure"] + [f"{lab} t{t}" for lab, t, _ in cols]

        def fmt(x):
            if isinstance(x, float):
                return f"{x:.3f}"
            if isinstance(x, list):
                return "/".join(f"{y:.2f}" for y in x)
            return str(x)

        md.append(table(head, [[k] + [fmt(v.get(k)) for _, _, v in cols] for k in keys]))
    args.json.write_text(json.dumps(js, indent=1, default=str), encoding="utf-8")
    args.md.write_text("\n".join(md) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
