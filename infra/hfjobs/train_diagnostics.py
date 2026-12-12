"""Why more steps did not help: reward spread of the training groups and per-phase training metrics.

    python infra/hfjobs/train_diagnostics.py --rows <rows.jsonl> --log A=<train.log> --log B=<train.log> \
        [--phases 400,800,1200] [--json out.json]

Rows: for each group, the spread of its rewards and the advantages Halo gives it (advantage_method quantile_norm,
halo/trainers/grpo/objective/advantages.py: rank-based, so a group's advantages have the same size whatever its
reward spread, and only exact ties get zero). Logs: per phase, mean loss, gradient norm (mean, p95, max), mean
log-prob of positive and negative completions (negative unclamped) and the gap between them, and how
often a negative row falls under the min_log_prob floor (no gradient below it).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path


def rankdata(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def quantile_norm(rewards: list[float]) -> list[float]:
    from statistics import NormalDist

    n = len(rewards)
    return [NormalDist().inv_cdf((r - 0.5) / n) for r in rankdata(rewards)]


def rows_stats(path: Path) -> dict:
    kinds = defaultdict(lambda: {"groups": 0, "completions": 0, "spread": [], "abs_adv": []})
    for line in path.open():
        row = json.loads(line)
        rewards = [float(r) for r in row["rewards"]]
        kind = "final" if row.get("turn") is None else f"turn {row['turn']}"
        for key in (kind, "all"):
            k = kinds[key]
            k["groups"] += 1
            k["completions"] += len(rewards)
            k["spread"].append(max(rewards) - min(rewards))
            if len(rewards) > 1 and max(rewards) > min(rewards):
                k["abs_adv"].append(st.mean(abs(a) for a in quantile_norm(rewards)))
    out = {}
    for key, k in kinds.items():
        s = sorted(k["spread"])
        n = len(s)
        out[key] = {
            "groups": k["groups"], "completions": k["completions"],
            "spread_median": s[n // 2], "spread_p90": s[int(0.9 * (n - 1))],
            "share_all_alike": sum(x == 0 for x in s) / n,
            "share_spread_lt_0.01": sum(0 < x < 0.01 for x in s) / n,
            "share_spread_lt_0.05": sum(0 < x < 0.05 for x in s) / n,
            "share_spread_lt_0.10": sum(0 < x < 0.10 for x in s) / n,
            "mean_abs_advantage_nondegenerate": st.mean(k["abs_adv"]) if k["abs_adv"] else 0.0,
        }
    return out


_KV = re.compile(r"'([\w/]+)': '?([-\d.e+]+|nan|inf)'?")


def log_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.open(errors="ignore"):
        if "'loss'" in line and "'grad_norm'" in line:
            d = {k: float(v) for k, v in _KV.findall(line)}
            rows.append(d)
    return rows


def phase_stats(rows: list[dict], bounds: list[int]) -> list[dict]:
    edges = [0] + bounds + [len(rows)]
    out = []
    for lo, hi in zip(edges, edges[1:]):
        c = rows[lo:hi]
        if not c:
            continue
        g = sorted(r["grad_norm"] for r in c)
        pos = [r["positive/logps_mean"] for r in c if "positive/logps_mean" in r]
        # Unclamped: the clamped value of a negative row is floored at min_log_prob_restriction, so it cannot be
        # compared with the positive rows' (halo/trainers/grpo/objective/offline_loss.py).
        neg = [r["negative/logps_unclamped_mean"] for r in c if "negative/logps_unclamped_mean" in r]
        out.append({
            "steps": f"{lo + 1}-{hi}", "loss_mean": st.mean(r["loss"] for r in c),
            "grad_norm_mean": st.mean(g), "grad_norm_p95": g[int(0.95 * (len(g) - 1))], "grad_norm_max": g[-1],
            "pos_logp_mean": st.mean(pos) if pos else None, "neg_logp_mean": st.mean(neg) if neg else None,
            "pos_minus_neg": (st.mean(pos) - st.mean(neg)) if pos and neg else None,
            "lr_end": c[-1].get("learning_rate"),
            "neg_floor_mean": st.mean(r.get("min_log_prob_restriction", float("nan")) for r in c),
            "share_steps_neg_below_floor": sum(r.get("negative/logps_unclamped_min", 0.0)
                                               < r.get("min_log_prob_restriction", -1e9) for r in c) / len(c),
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--log", action="append", default=[], help="NAME=path of a train.log")
    ap.add_argument("--phases", default="400,800,1200")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    report = {"rows": rows_stats(args.rows), "runs": {}}
    print("| Rows | Groups | Completions | Median spread | p90 spread | All alike (dropped) | Spread < 0.01 | "
          "< 0.05 | < 0.10 |\n|---|---|---|---|---|---|---|---|---|")
    for key in sorted(report["rows"], key=lambda k: (k != "all", k)):
        r = report["rows"][key]
        print(f"| {key} | {r['groups']} | {r['completions']} | {r['spread_median']:.3f} | {r['spread_p90']:.3f} | "
              f"{100 * r['share_all_alike']:.1f} % | {100 * r['share_spread_lt_0.01']:.1f} % | "
              f"{100 * r['share_spread_lt_0.05']:.1f} % | {100 * r['share_spread_lt_0.10']:.1f} % |")
    bounds = [int(x) for x in args.phases.split(",")]
    for spec in args.log:
        name, _, path = spec.partition("=")
        phases = phase_stats(log_rows(Path(path)), bounds)
        report["runs"][name] = phases
        print(f"\nRun {name}\n\n| Steps | Loss | Grad norm mean | p95 | max | log-p positive | "
              "log-p negative (unclamped) | gap | negative floor | steps with a negative row under it | LR at end |"
              "\n|---|---|---|---|---|---|---|---|---|---|---|")
        for p in phases:
            print(f"| {p['steps']} | {p['loss_mean']:+.4f} | {p['grad_norm_mean']:.3f} | {p['grad_norm_p95']:.2f} | "
                  f"{p['grad_norm_max']:.2f} | {p['pos_logp_mean']:.4f} | {p['neg_logp_mean']:.4f} | "
                  f"{p['pos_minus_neg']:+.4f} | {p['neg_floor_mean']:.2f} | "
                  f"{100 * p['share_steps_neg_below_floor']:.0f} % | {p['lr_end']:.2e} |")
    if args.json:
        args.json.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
