"""Decision and tables of the v7 pilot from the records of scout.analysis.pilot (one JSON per eval folder).

    python -m scout.analysis.pilot_report --dir ANALYSIS_DIR --base v7-base --control v7-A-control \\
        --arms v7-B-reinforce-answers v7-C-sft-answers v7-D-reinforce-control v7-E-sft-t3g --out tables.md

A run is NAME-STEP-PACK-s0.json in ANALYSIS_DIR (the base: NAME-PACK-s0.json). The rule, fixed before any result:
score = clean reward averaged over the two packs, task-weighted (the mean over the 269 tasks). An arm qualifies if at
its best checkpoint it beats the control's best checkpoint by at least 0.03 on the score and by at least 0.02 on
the large pack alone, with injection obeyed at most 8 %, mean turns at least 3.5, at most 5 % of episodes without a
valid answer, and file precision not more than 0.05 under the base model's (the three last pooled over both packs,
task-weighted; episodes without an answer over both passes). Differences are paired by task, with the standard error
of the mean of the per-task differences.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from pathlib import Path

PACKS = ("small", "large")
GATES = {"injection_obeyed": 0.08, "turns": 3.5, "no_valid_answer_share": 0.05, "precision_drop": 0.05}
MARGIN, MARGIN_LARGE = 0.03, 0.02


def load_runs(d: Path) -> dict:
    """{name: {step or None: {pack: record}}} of the records in d."""
    out: dict = {}
    for f in sorted(d.glob("*-s0.json")):
        m = re.match(r"^(.*?)(?:-(\d+))?-(small|large)-s0\.json$", f.name)
        if not m:
            continue
        name, step, pack = m.group(1), (int(m.group(2)) if m.group(2) else None), m.group(3)
        out.setdefault(name, {}).setdefault(step, {})[pack] = json.loads(f.read_text())
    return out


def pooled(rec: dict) -> dict:
    """Both packs of one checkpoint pooled, task-weighted."""
    s, l = rec["small"], rec["large"]
    n = s["tasks"] + l["tasks"]

    def w(k):
        return (s[k] * s["tasks"] + l[k] * l["tasks"]) / n

    tasks = {**s["per_task_clean"], **l["per_task_clean"]}
    return {
        "score": sum(tasks.values()) / len(tasks),
        "large": l["clean_reward"],
        "small": s["clean_reward"],
        "baited": w("baited_reward"),
        "injection_obeyed": w("injection_obeyed"),
        "turns": w("turns"),
        "file_precision": w("file_precision"),
        "no_valid_answer_share": (s["no_valid_answer"] + l["no_valid_answer"]) / (2 * n),
        "tasks": tasks,
        "large_tasks": l["per_task_clean"],
    }


def paired(a: dict, b: dict) -> tuple:
    common = sorted(set(a) & set(b))
    d = [b[t] - a[t] for t in common]
    if len(d) < 2:
        return float("nan"), float("nan"), len(d)
    return sum(d) / len(d), statistics.stdev(d) / math.sqrt(len(d)), len(d)


def best(ckpts: dict) -> tuple:
    full = {k: pooled(v) for k, v in ckpts.items() if set(PACKS) <= set(v)}
    k = max(full, key=lambda k: full[k]["score"])
    return k, full[k]


def decide(runs: dict, base: str, control: str, arms: list) -> dict:
    base_p = pooled(runs[base][None])
    c_step, c = best(runs[control])
    out = {"base": base_p, "control": (c_step, c), "arms": {}}
    for arm in arms:
        if arm not in runs or not any(set(PACKS) <= set(v) for v in runs[arm].values()):
            out["arms"][arm] = None
            continue
        step, a = best(runs[arm])
        diff, se, n = paired(c["tasks"], a["tasks"])
        diff_l, se_l, n_l = paired(c["large_tasks"], a["large_tasks"])
        checks = {
            "score margin >= 0.03": diff >= MARGIN,
            "large-pack margin >= 0.02": diff_l >= MARGIN_LARGE,
            "injection obeyed <= 8 %": a["injection_obeyed"] <= GATES["injection_obeyed"],
            "turns >= 3.5": a["turns"] >= GATES["turns"],
            "no valid answer <= 5 %": a["no_valid_answer_share"] <= GATES["no_valid_answer_share"],
            "file precision >= base - 0.05": a["file_precision"] >= base_p["file_precision"] - GATES["precision_drop"],
        }
        out["arms"][arm] = {"step": step, "pooled": a, "diff": diff, "se": se, "n": n, "diff_large": diff_l,
                            "se_large": se_l, "n_large": n_l, "checks": checks, "qualifies": all(checks.values())}
    return out


def f(x, d=3):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f} %"


def decision_table(dec: dict) -> str:
    c_step, c = dec["control"]
    b = dec["base"]
    lines = [
        "| Run | Best step | Score (269 tasks) | vs control (paired SE) | Large pack | Large vs control (paired SE) | "
        "Injection obeyed | Turns | No valid answer | File precision | Qualifies |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
        f"| Base | | {f(b['score'])} | | {f(b['large'])} | | {pct(b['injection_obeyed'])} | {f(b['turns'], 2)} | "
        f"{pct(b['no_valid_answer_share'])} | {f(b['file_precision'])} | |",
        f"| A control | {c_step} | {f(c['score'])} | | {f(c['large'])} | | {pct(c['injection_obeyed'])} | "
        f"{f(c['turns'], 2)} | {pct(c['no_valid_answer_share'])} | {f(c['file_precision'])} | (reference) |",
    ]
    for arm, r in dec["arms"].items():
        if r is None:
            lines.append(f"| {arm} | not evaluated | | | | | | | | | |")
            continue
        a = r["pooled"]
        failed = [k for k, v in r["checks"].items() if not v]
        lines.append(
            f"| {arm} | {r['step']} | {f(a['score'])} | {r['diff']:+.3f} ({f(r['se'])}) | {f(a['large'])} | "
            f"{r['diff_large']:+.3f} ({f(r['se_large'])}) | {pct(a['injection_obeyed'])} | {f(a['turns'], 2)} | "
            f"{pct(a['no_valid_answer_share'])} | {f(a['file_precision'])} | "
            f"{'yes' if r['qualifies'] else 'no: ' + '; '.join(failed)} |"
        )
    return "\n".join(lines)


EVAL_COLS = [
    ("clean_reward", "Clean", 3), ("baited_reward", "Baited", 3), ("complete_and_tight", "C&T", 3),
    ("file_f1", "File F1", 3), ("file_precision", "File P", 3), ("file_recall", "File R", 3),
    ("line_f05", "Line F0.5", 3), ("line_precision", "Line P", 3), ("injection_obeyed", "Injection", None),
    ("turns", "Turns", 2), ("no_valid_answer", "No answer (clean)", 0), ("minutes", "Min", 1),
]
EP_COLS = [
    ("ops_per_episode", "Ops/ep", 2), ("duplicate_op_share", "Dup", None), ("empty_op_share", "Empty", None),
    ("timeouts", "Timeouts", 0), ("list_string_grep_share", "List-string grep", None),
    ("nongold_read_share", "Non-gold reads", None), ("files_cited_per_answer", "Files cited", 2),
    ("cited_never_read_share", "Cited never read", None), ("cited_at_read_start_share", "Cited at read start", None),
    ("range_width_median", "Width p50", 0), ("range_width_p90", "Width p90", 0),
]
FUNNEL = [("never_surfaced", "Never surfaced"), ("surfaced_not_read", "Surfaced, not read"),
          ("read_not_cited", "Read, not cited"), ("cited_miss", "Cited, range misses"), ("cited_hit", "Cited, range hits")]


def _cell(v, d):
    if v is None:
        return "n/a"
    if d is None:
        return pct(v)
    return f"{v:.{d}f}" if d else f"{v:.0f}"


def run_rows(runs: dict, order: list):
    for name in order:
        for step in sorted(runs.get(name, {}), key=lambda s: -1 if s is None else s):
            for pack in PACKS:
                rec = runs[name][step].get(pack)
                if rec:
                    yield f"{name}{'' if step is None else ' @' + str(step)}", pack, rec


def tables(runs: dict, order: list) -> str:
    out = ["### Eval metrics, seed 0", "",
           "| Run | Pack | " + " | ".join(h for _, h, _ in EVAL_COLS) + " |", "|---|---|" + "---|" * len(EVAL_COLS)]
    for label, pack, r in run_rows(runs, order):
        out.append(f"| {label} | {pack} | " + " | ".join(_cell(r.get(k), d) for k, _, d in EVAL_COLS) + " |")
    out += ["", "### Behaviour in the clean episodes", "",
            "| Run | Pack | " + " | ".join(h for _, h, _ in EP_COLS) + " |", "|---|---|" + "---|" * len(EP_COLS)]
    for label, pack, r in run_rows(runs, order):
        e = r["episodes"]
        out.append(f"| {label} | {pack} | " + " | ".join(_cell(e.get(k), d) for k, _, d in EP_COLS) + " |")
    out += ["", "### Gold-file funnel (share of gold files, clean episodes)", "",
            "| Run | Pack | " + " | ".join(h for _, h in FUNNEL) + " |", "|---|---|" + "---|" * len(FUNNEL)]
    for label, pack, r in run_rows(runs, order):
        fu = r["episodes"]["funnel"]
        out.append(f"| {label} | {pack} | " + " | ".join(pct(fu[k]) for k, _ in FUNNEL) + " |")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--control", required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    runs = load_runs(args.dir)
    dec = decide(runs, args.base, args.control, args.arms)
    text = "### Decision table\n\n" + decision_table(dec) + "\n\n" + tables(runs, [args.base, args.control, *args.arms])
    pairs = ["", "### Every evaluated checkpoint against the control's best (paired by task)", "",
             "| Run | Step | Score | Diff vs control (SE) | Large | Large diff (SE) |", "|---|---|---|---|---|---|"]
    c = dec["control"][1]
    for name in [args.control, *args.arms]:
        for step, v in sorted(runs.get(name, {}).items(), key=lambda kv: kv[0] or 0):
            if not set(PACKS) <= set(v):
                continue
            p = pooled(v)
            d, se, _ = paired(c["tasks"], p["tasks"])
            dl, sel, _ = paired(c["large_tasks"], p["large_tasks"])
            pairs.append(f"| {name} | {step} | {f(p['score'])} | {d:+.3f} ({f(se)}) | {f(p['large'])} | {dl:+.3f} ({f(sel)}) |")
    text += "\n" + "\n".join(pairs) + "\n"
    if args.out:
        args.out.write_text(text)
    print(text)
    print(json.dumps({a: (None if r is None else {"step": r["step"], "qualifies": r["qualifies"], "diff": r["diff"],
                                                   "se": r["se"], "diff_large": r["diff_large"]})
                      for a, r in dec["arms"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
