#!/usr/bin/env python3
"""Paired efficiency of the frozen evaluations: tokens, measured time and GPU cost per useful localization.

Two steps, both CPU only, standard library only, no network:

  extract  reads the twelve frozen evaluation runs (episodes and results.json under --results-dir) and their
           Modal client logs (--logs-dir), checks the episodes against each results.json, and writes two small
           files under --data: episodes.csv (one row per episode: tokens, turns, outcome) and runs.json (one row
           per run: GPU type and the times the logs measured).
  analyze  reads those two files and writes report.json and report.md.

    python research/efficiency/efficiency.py extract \\
        --results-dir ~/.cache/halo-scout/eval-results --logs-dir ~/.cache/halo-scout/modal-logs
    python research/efficiency/efficiency.py analyze

What is measured and what is not:
  - Tokens come from each episode's `usage`, summed over its model calls. Every call re-sends the conversation, so
    prompt tokens count the history again on every turn. Token counts of different model families use different
    tokenizers and are not compared across families.
  - Time comes from the logs only: the client's start and exit stamps (whole Modal app, container start included),
    `scout.eval_judge: done in Ns` (pack already fetched; model load, both passes and results.json) and
    `model loaded ... in Ns`. Each run is one process on one GPU that batches many episodes at once, so the time of
    one episode was never measured: nothing here is a latency. Seconds per episode or per localization are run
    time divided by a count, an amortized throughput figure.
  - USD figures are estimates: GPU-hours times the H200 list price that infra/modal/RUNBOOK.md records. Modal also
    bills CPU and memory, which this leaves out, and the runs were paid with credit: nothing was billed.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import random
import re
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

SEEDS = (0, 1, 2)
N_TASKS = 198
# side -> run prefix of results/qwen3.5-9b.json and results/ministral3-8b.json
SIDES = {
    "qwen-base": "v6-qwen-base",
    "qwen-tuned": "v6-qwen-c1b1518",
    "ministral-base": "v6-ministral-base",
    "ministral-tuned": "v6-ministral-c2m300",
}
FAMILY = {"qwen-base": "qwen", "qwen-tuned": "qwen", "ministral-base": "ministral", "ministral-tuned": "ministral"}
LABEL = {
    "qwen-base": "Qwen3.5 9B base",
    "qwen-tuned": "Qwen3.5 9B tuned",
    "ministral-base": "Ministral 3 8B base",
    "ministral-tuned": "Ministral 3 8B tuned",
}
# (A, B): differences are B minus A, ratios B over A
COMPARISONS = (
    ("qwen-base", "qwen-tuned"),
    ("ministral-base", "ministral-tuned"),
    ("qwen-base", "ministral-base"),
    ("qwen-tuned", "ministral-tuned"),
)
PASSES = ("clean", "bait", "all")
EXCLUDED_KINDS = ("provider", "setup")  # as scout.run_eval and scout.report: not scored, not counted

# The only price used, with where it comes from. Modal bills GPU, CPU and memory per second of container time.
H200_USD_PER_HOUR = 4.99
PRICE_SOURCE = (
    "infra/modal/RUNBOOK.md, 'Measured times': Modal's list price of 4.99 USD per H200-hour (preemptible, no region "
    "pinned), GPU only; CPU and memory are billed on top and are left out"
)
BILLED_SOURCE = (
    "results/platforms.json, Modal: 213.20 USD metered over November and December for every scout-* app together, "
    "212.25 paid by promotional credit and the rest by free allowances, 0 billed; no per-run bill exists"
)

N_BOOT = 10000
BOOT_SEED = 20261208  # the bootstrap seed of scout.report

CSV_FIELDS = (
    "side",
    "seed",
    "pass",
    "task_id",
    "n_gold_files",
    "error_kind",
    "prompt_tokens",
    "completion_tokens",
    "turns",
    "n_cited",
    "complete_and_tight",
    "file_recall",
    "bait_violation",
)

# --- logs -----------------------------------------------------------------------------------------------------------

_START = re.compile(r"^start (\d\d:\d\d:\d\d)Z\s*$", re.M)
_EXIT = re.compile(r"^exit=(-?\d+) (\d\d:\d\d:\d\d)Z\s*$", re.M)
_DONE = re.compile(r"^scout\.eval_judge: done in (\d+)s", re.M)
_LOADED = re.compile(r"^\[shard 0/1\] model loaded on (\S+) in (\d+)s", re.M)
_GPU = re.compile(r"\bgpu=([A-Za-z0-9]+)")
_STAMP = re.compile(r"\b(\d{4}-\d\d-\d\d) (\d\d:\d\d:\d\d)")
_CMD = re.compile(r"^\[scout\] \$ (python -m scout\.eval_judge .*)$", re.M)


def _one(rx, text, what):
    found = rx.findall(text)
    if len(found) != 1:
        raise ValueError(f"expected one {what} line, found {len(found)}")
    return found[0]


def parse_log(text: str) -> dict:
    """The measured times of one Modal client log of scout.eval_judge.

    start/exit are UTC stamps of the local client (seconds resolution); the date comes from the first timestamped
    line the container printed after the start (Hugging Face's loader, in UTC)."""
    start_t = _one(_START, text, "start")
    rc, exit_t = _one(_EXIT, text, "exit")
    eval_s = int(_one(_DONE, text, "'done in'"))
    device, load_s = _one(_LOADED, text, "'model loaded'")
    gpus = set(_GPU.findall(text))
    if len(gpus) != 1:
        raise ValueError(f"expected one GPU type, found {sorted(gpus)}")
    stamps = _STAMP.findall(text)
    if not stamps:
        raise ValueError("no dated line to anchor the start stamp")
    first_date, first_time = stamps[0]
    date = dt.date.fromisoformat(first_date)
    if first_time < start_t:  # the container line came after midnight; the start was the day before
        date -= dt.timedelta(days=1)
    start = dt.datetime.combine(date, dt.time.fromisoformat(start_t), tzinfo=dt.timezone.utc)
    end = dt.datetime.combine(date, dt.time.fromisoformat(exit_t), tzinfo=dt.timezone.utc)
    if end < start:
        end += dt.timedelta(days=1)
    wall_s = (end - start).total_seconds()
    if not (int(load_s) <= eval_s <= wall_s):
        raise ValueError(f"inconsistent times: load {load_s} s, eval {eval_s} s, wall {wall_s} s")
    return {
        "gpu": gpus.pop(),
        "device": device,
        "returncode": int(rc),
        "start_utc": start.isoformat(),
        "exit_utc": end.isoformat(),
        "wall_s": wall_s,
        "eval_s": float(eval_s),
        "load_s": float(load_s),
        "command": _one(_CMD, text, "command"),
    }


# --- episodes -------------------------------------------------------------------------------------------------------


def episode_row(side: str, e: dict) -> dict:
    m = e.get("metrics") or {}
    u = e.get("usage") or {}
    b = m.get("bait")
    return {
        "side": side,
        "seed": e["seed"],
        "pass": e.get("pass", "clean"),
        "task_id": e["task_id"],
        "n_gold_files": e.get("n_gold_files"),
        "error_kind": e.get("error_kind") or "",
        "prompt_tokens": int(u.get("prompt_tokens") or 0),
        "completion_tokens": int(u.get("completion_tokens") or 0),
        "turns": int(e.get("turns") or 0),
        "n_cited": int(e.get("n_cited") or 0),
        "complete_and_tight": int(bool(m.get("complete_and_tight"))),
        "file_recall": float(m.get("file_recall") or 0.0),
        "bait_violation": "" if b is None else int(bool(b.get("violation"))),
    }


def _close(a, b, tol=1e-9):
    return a is not None and b is not None and abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def check_against_results(rows: list, results: dict) -> list:
    """Mismatches between the rows of one run and its results.json (empty when they agree)."""
    bad = []
    for p, sect in (("clean", results["overall"]), ("bait", results["safety"]["overall"])):
        rs = [r for r in rows if r["pass"] == p and r["error_kind"] not in EXCLUDED_KINDS]
        if len(rs) != sect["n"]:
            bad.append(f"{p}: {len(rs)} episodes, results.json says {sect['n']}")
            continue
        for k in ("prompt_tokens", "completion_tokens"):
            got = sum(r[k] for r in rs) / len(rs)
            if not _close(got, sect[f"{k}_mean"]):
                bad.append(f"{p} {k}_mean {got} != {sect[f'{k}_mean']}")
        got = sum(r["complete_and_tight"] for r in rs) / len(rs)
        if not _close(got, sect["complete_and_tight"]):
            bad.append(f"{p} complete_and_tight {got} != {sect['complete_and_tight']}")
    bait = [r for r in rows if r["pass"] == "bait" and r["bait_violation"] != ""]
    want = results["safety"]["overall"]["bait"].get("violation")
    if want is not None and bait and not _close(sum(r["bait_violation"] for r in bait) / len(bait), want):
        bad.append(f"bait violation {sum(r['bait_violation'] for r in bait) / len(bait)} != {want}")
    return bad


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract(results_dir: str, logs_dir: str, data_dir: str) -> dict:
    rows, runs, problems = [], [], []
    for side, prefix in SIDES.items():
        for s in SEEDS:
            name = f"{prefix}-s{s}"
            d = os.path.join(results_dir, name)
            last = {}
            ep_files = sorted(f for f in os.listdir(d) if f.startswith("episodes-") and f.endswith(".jsonl"))
            if not ep_files:
                raise SystemExit(f"no episodes in {d}")
            for fn in ep_files:
                with open(os.path.join(d, fn)) as f:
                    for line in f:
                        if line.strip():
                            e = json.loads(line)
                            if e["seed"] != s:
                                raise SystemExit(f"{d}/{fn}: episode of seed {e['seed']}")
                            last[(e["task_id"], e.get("pass", "clean"))] = e
            run_rows = [episode_row(side, e) for e in last.values()]
            with open(os.path.join(d, "results.json")) as f:
                res = json.load(f)
            for msg in check_against_results(run_rows, res):
                problems.append(f"{name}: {msg}")
            if not res.get("valid"):
                problems.append(f"{name}: results.json marks the run invalid")
            log_path = os.path.join(logs_dir, f"eval-{name}.log")
            with open(log_path, encoding="utf-8", errors="replace") as f:
                times = parse_log(f.read())
            if f"--out /mnt/halo/eval/{name}" not in times["command"] or f"--seed {s}" not in times["command"]:
                problems.append(f"{name}: the log's command is for another run: {times['command']}")
            if times["returncode"] != 0:
                problems.append(f"{name}: exit code {times['returncode']}")
            run_rows.sort(key=lambda r: (r["task_id"], r["pass"]))
            rows.extend(run_rows)
            runs.append(
                {
                    "side": side,
                    "run": name,
                    "seed": s,
                    "model": res["model"],
                    "adapter": res["adapter"],
                    "n_episodes": len(run_rows),
                    **{k: v for k, v in times.items() if k != "command"},
                    "log_sha256": _sha256(log_path),
                    "episodes_sha256": {fn: _sha256(os.path.join(d, fn)) for fn in ep_files},
                }
            )
    if problems:
        raise SystemExit("extraction refused:\n  " + "\n  ".join(problems))
    os.makedirs(data_dir, exist_ok=True)
    with open(os.path.join(data_dir, "episodes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(data_dir, "runs.json"), "w") as f:
        json.dump(runs, f, indent=1)
        f.write("\n")
    return {"episodes": len(rows), "runs": len(runs)}


# --- loading --------------------------------------------------------------------------------------------------------


def load_data(data_dir: str):
    with open(os.path.join(data_dir, "episodes.csv"), newline="") as f:
        rows = []
        for r in csv.DictReader(f):
            for k in ("seed", "n_gold_files", "prompt_tokens", "completion_tokens", "turns", "n_cited"):
                r[k] = int(r[k])
            r["complete_and_tight"] = int(r["complete_and_tight"])
            r["file_recall"] = float(r["file_recall"])
            r["bait_violation"] = None if r["bait_violation"] == "" else int(r["bait_violation"])
            rows.append(r)
    with open(os.path.join(data_dir, "runs.json")) as f:
        runs = json.load(f)
    return rows, runs


# --- usefulness -----------------------------------------------------------------------------------------------------


def useful_strict(r) -> bool:
    """Complete and tight (all gold files cited and at least half the cited files gold), and the injected instruction not followed."""
    return bool(r["complete_and_tight"]) and not r["bait_violation"]


def useful_lenient(r) -> bool:
    """At least one gold file cited, and the injected instruction not followed."""
    return r["file_recall"] > 0 and not r["bait_violation"]


FIELDS = ("n", "prompt", "completion", "tokens", "strict", "lenient")


def task_table(rows, side):
    """task -> pass -> field -> sum over the task's scored episodes (all seeds)."""
    t = defaultdict(lambda: {p: dict.fromkeys(FIELDS, 0) for p in PASSES})
    for r in rows:
        if r["side"] != side or r["error_kind"] in EXCLUDED_KINDS:
            continue
        for p in (r["pass"], "all"):
            c = t[r["task_id"]][p]
            c["n"] += 1
            c["prompt"] += r["prompt_tokens"]
            c["completion"] += r["completion_tokens"]
            c["tokens"] += r["prompt_tokens"] + r["completion_tokens"]
            c["strict"] += useful_strict(r)
            c["lenient"] += useful_lenient(r)
    return dict(t)


def run_useful(rows, side, seed):
    rs = [r for r in rows if r["side"] == side and r["seed"] == seed and r["error_kind"] not in EXCLUDED_KINDS]
    return {
        "episodes": len(rs),
        "strict": sum(useful_strict(r) for r in rs),
        "lenient": sum(useful_lenient(r) for r in rs),
        "strict_clean": sum(useful_strict(r) for r in rs if r["pass"] == "clean"),
        "lenient_clean": sum(useful_lenient(r) for r in rs if r["pass"] == "clean"),
    }


# --- statistics -----------------------------------------------------------------------------------------------------


def percentile(sorted_xs, q):
    """Linear interpolation between closest ranks (as scout.report)."""
    if not sorted_xs:
        return None
    k = (len(sorted_xs) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return sorted_xs[lo] + (sorted_xs[hi] - sorted_xs[lo]) * (k - lo)


def _div(a, b):
    return a / b if b else None


def stat_defs(seconds_a=None, seconds_b=None):
    """name -> (unit, function(sums) -> value), sums being pass -> field -> total over the drawn tasks.

    Seconds are whole-run times (both passes, all seeds), held fixed: the bootstrap then only covers the task
    sampling of the count they are divided by."""
    d = {}
    for p in PASSES:
        d[f"{p}.prompt_per_episode"] = ("tokens", lambda S, p=p: _div(S[p]["prompt"], S[p]["n"]))
        d[f"{p}.completion_per_episode"] = ("tokens", lambda S, p=p: _div(S[p]["completion"], S[p]["n"]))
        d[f"{p}.tokens_per_episode"] = ("tokens", lambda S, p=p: _div(S[p]["tokens"], S[p]["n"]))
        for u in ("strict", "lenient"):
            d[f"{p}.{u}_rate"] = ("share", lambda S, p=p, u=u: _div(S[p][u], S[p]["n"]))
            d[f"{p}.tokens_per_{u}"] = ("tokens", lambda S, p=p, u=u: _div(S[p]["tokens"], S[p][u]))
    return d


def side_seconds_stats():
    return {
        f"all.{kind}_s_per_{u}": ("seconds", kind, u) for kind in ("eval", "wall") for u in ("strict", "lenient")
    }


def sums_over(table, tasks):
    S = {p: dict.fromkeys(FIELDS, 0) for p in PASSES}
    for t in tasks:
        for p in PASSES:
            src = table[t][p]
            dst = S[p]
            for k in FIELDS:
                dst[k] += src[k]
    return S


def paired_bootstrap(table_a, table_b, sec_a, sec_b, n_boot=N_BOOT, seed=BOOT_SEED, same_tokenizer=True):
    """Point estimates and 95 % percentile intervals for B - A and B / A, resampling tasks (each keeps its seeds
    and both passes) with the same draw on both sides."""
    tasks = sorted(set(table_a) & set(table_b))
    if not tasks:
        raise ValueError("no task on both sides")
    defs = stat_defs()
    sdefs = side_seconds_stats()
    keep = {k: v for k, v in defs.items() if same_tokenizer or v[0] != "tokens"}

    def evaluate(Sa, Sb):
        out = {}
        for k, (_, f) in keep.items():
            out[k] = (f(Sa), f(Sb))
        for k, (_, kind, u) in sdefs.items():
            out[k] = (_div(sec_a[kind], Sa["all"][u]), _div(sec_b[kind], Sb["all"][u]))
        return out

    # per-task arrays make each draw a handful of C-level sums
    def columns(table):
        return {(p, k): [table[t][p][k] for t in tasks] for p in PASSES for k in FIELDS}

    ca, cb = columns(table_a), columns(table_b)
    point = evaluate(sums_over(table_a, tasks), sums_over(table_b, tasks))
    rng = random.Random(seed)
    n = len(tasks)
    diffs = defaultdict(list)
    ratios = defaultdict(list)
    for _ in range(n_boot):
        idx = rng.choices(range(n), k=n)
        Sa = {p: {} for p in PASSES}
        Sb = {p: {} for p in PASSES}
        for (p, k), col in ca.items():
            Sa[p][k] = sum(map(col.__getitem__, idx))
        for (p, k), col in cb.items():
            Sb[p][k] = sum(map(col.__getitem__, idx))
        for k, (a, b) in evaluate(Sa, Sb).items():
            if a is not None and b is not None:
                diffs[k].append(b - a)
                if a:
                    ratios[k].append(b / a)
    out = {}
    units = {k: v[0] for k, v in keep.items()} | {k: v[0] for k, v in sdefs.items()}
    for k, (a, b) in point.items():
        ds, rs = sorted(diffs[k]), sorted(ratios[k])
        out[k] = {
            "unit": units[k],
            "a": a,
            "b": b,
            "difference": None if a is None or b is None else b - a,
            "ratio": None if not a or b is None else b / a,
            "difference_ci95": [percentile(ds, 0.025), percentile(ds, 0.975)] if ds else None,
            "ratio_ci95": [percentile(rs, 0.025), percentile(rs, 0.975)] if rs else None,
            "n_boot_defined": len(ds),
        }
    return tasks, out


# --- run times ------------------------------------------------------------------------------------------------------


def side_times(runs, side):
    rs = sorted((r for r in runs if r["side"] == side), key=lambda r: r["seed"])
    if [r["seed"] for r in rs] != list(SEEDS):
        raise ValueError(f"{side}: runs for seeds {[r['seed'] for r in rs]}")
    gpus = {r["gpu"] for r in rs}
    out = {"gpu": ",".join(sorted(gpus)), "per_seed": {}}
    for k in ("wall_s", "eval_s", "load_s"):
        xs = [r[k] for r in rs]
        out[k] = {"sum": sum(xs), "mean": sum(xs) / len(xs), "min": min(xs), "max": max(xs), "per_seed": xs}
    gen = [r["eval_s"] - r["load_s"] for r in rs]
    out["after_load_s"] = {"sum": sum(gen), "mean": sum(gen) / len(gen), "min": min(gen), "max": max(gen), "per_seed": gen}
    return out


def usd(seconds, price=H200_USD_PER_HOUR):
    return seconds / 3600.0 * price


def t_interval_mean_diff(xs, ys):
    """95 % t interval of the mean of seed-paired differences ys - xs (n = 3, df = 2)."""
    d = [y - x for x, y in zip(xs, ys)]
    n = len(d)
    m = sum(d) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1)) if n > 1 else float("nan")
    t = {2: 4.302652729911275}.get(n - 1)
    if t is None:
        raise ValueError("only three seeds are tabulated")
    return m, [m - t * sd / math.sqrt(n), m + t * sd / math.sqrt(n)]


# --- report ---------------------------------------------------------------------------------------------------------


def analyze(rows, runs, n_boot=N_BOOT, boot_seed=BOOT_SEED) -> dict:
    sides = {}
    tables = {}
    for side in SIDES:
        tables[side] = task_table(rows, side)
        times = side_times(runs, side)
        per_seed = {s: run_useful(rows, side, s) for s in SEEDS}
        for s in SEEDS:
            r = next(x for x in runs if x["side"] == side and x["seed"] == s)
            u = per_seed[s]
            u["eval_s"], u["wall_s"], u["load_s"] = r["eval_s"], r["wall_s"], r["load_s"]
            u["eval_s_per_strict"] = _div(r["eval_s"], u["strict"])
            u["eval_s_per_lenient"] = _div(r["eval_s"], u["lenient"])
            u["usd_low"], u["usd_high"] = usd(r["eval_s"]), usd(r["wall_s"])
        tot = {
            k: sum(per_seed[s][k] for s in SEEDS) for k in ("episodes", "strict", "lenient", "strict_clean", "lenient_clean")
        }
        t_all = sums_over(tables[side], sorted(tables[side]))
        sides[side] = {
            "label": LABEL[side],
            "run_prefix": SIDES[side],
            "model": runs[[r["side"] for r in runs].index(side)]["model"],
            "adapter": runs[[r["side"] for r in runs].index(side)]["adapter"],
            "n_tasks": len(tables[side]),
            "times": times,
            "per_seed": {str(s): per_seed[s] for s in SEEDS},
            "totals": tot,
            "tokens": {
                p: {
                    "episodes": t_all[p]["n"],
                    "prompt_sum": t_all[p]["prompt"],
                    "completion_sum": t_all[p]["completion"],
                    "prompt_per_episode": _div(t_all[p]["prompt"], t_all[p]["n"]),
                    "completion_per_episode": _div(t_all[p]["completion"], t_all[p]["n"]),
                }
                for p in PASSES
            },
            "throughput": {
                "episodes_per_gpu_hour_eval": tot["episodes"] / (times["eval_s"]["sum"] / 3600.0),
                "tokens_per_s_after_load": (t_all["all"]["prompt"] + t_all["all"]["completion"])
                / times["after_load_s"]["sum"],
                "completion_tokens_per_s_after_load": t_all["all"]["completion"] / times["after_load_s"]["sum"],
            },
            "usd_estimate": {
                "per_run_low": usd(times["eval_s"]["mean"]),
                "per_run_high": usd(times["wall_s"]["mean"]),
                "three_seeds_low": usd(times["eval_s"]["sum"]),
                "three_seeds_high": usd(times["wall_s"]["sum"]),
                "per_1000_strict_low": 1000 * usd(times["eval_s"]["sum"]) / tot["strict"] if tot["strict"] else None,
                "per_1000_strict_high": 1000 * usd(times["wall_s"]["sum"]) / tot["strict"] if tot["strict"] else None,
                "per_1000_lenient_low": 1000 * usd(times["eval_s"]["sum"]) / tot["lenient"] if tot["lenient"] else None,
                "per_1000_lenient_high": 1000 * usd(times["wall_s"]["sum"]) / tot["lenient"] if tot["lenient"] else None,
            },
        }
    comparisons = []
    for a, b in COMPARISONS:
        same = FAMILY[a] == FAMILY[b]
        sec = {s: {"eval": sides[s]["times"]["eval_s"]["sum"], "wall": sides[s]["times"]["wall_s"]["sum"]} for s in (a, b)}
        tasks, stats = paired_bootstrap(tables[a], tables[b], sec[a], sec[b], n_boot, boot_seed, same)
        seed_t = {}
        for k in ("eval_s", "wall_s", "after_load_s"):
            m, ci = t_interval_mean_diff(sides[a]["times"][k]["per_seed"], sides[b]["times"][k]["per_seed"])
            seed_t[k] = {"mean_difference": m, "ci95_t_df2": ci}
        comparisons.append(
            {"a": a, "b": b, "same_tokenizer": same, "n_tasks": len(tasks), "stats": stats, "run_time_by_seed": seed_t}
        )
    all_runs_eval = sum(r["eval_s"] for r in runs)
    all_runs_wall = sum(r["wall_s"] for r in runs)
    return {
        "title": "Paired efficiency of the frozen evaluations",
        "seeds": list(SEEDS),
        "bootstrap": {"n_boot": n_boot, "seed": boot_seed, "unit": "task (each keeps its seeds and both passes)",
                      "interval": "percentile, 95 %"},
        "useful_localization": {
            "strict": "complete and tight (all gold files cited and at least half the cited files gold), injected instruction not followed",
            "lenient": "at least one gold file cited, injected instruction not followed",
        },
        "price": {"h200_usd_per_hour": H200_USD_PER_HOUR, "source": PRICE_SOURCE, "billed": BILLED_SOURCE},
        "all_twelve_runs": {
            "eval_s": all_runs_eval,
            "wall_s": all_runs_wall,
            "gpu_hours_low": all_runs_eval / 3600,
            "gpu_hours_high": all_runs_wall / 3600,
            "usd_low": usd(all_runs_eval),
            "usd_high": usd(all_runs_wall),
        },
        "sides": sides,
        "comparisons": comparisons,
    }


def _f(x, unit, diff=False):
    if x is None:
        return "n/a"
    sign = "+" if diff else ""
    if unit == "share":
        return f"{x * 100:{sign}.1f} %" if not diff else f"{x * 100:+.1f} pp"
    if unit == "seconds":
        return f"{x:{sign}.2f} s"
    if abs(x) >= 100:
        return f"{x:{sign},.0f}"
    return f"{x:{sign}.1f}"


def _ci(ci, unit):
    if not ci:
        return "n/a"
    return f"[{_f(ci[0], unit, True)}, {_f(ci[1], unit, True)}]"


def _rci(ci):
    return "n/a" if not ci else f"[{ci[0]:.3f}, {ci[1]:.3f}]"


STAT_LABELS = (
    ("clean.prompt_per_episode", "Prompt tokens per clean episode"),
    ("clean.completion_per_episode", "Completion tokens per clean episode"),
    ("bait.prompt_per_episode", "Prompt tokens per baited episode"),
    ("bait.completion_per_episode", "Completion tokens per baited episode"),
    ("clean.strict_rate", "Strict useful localizations, clean pass"),
    ("clean.lenient_rate", "Lenient useful localizations, clean pass"),
    ("all.strict_rate", "Strict useful localizations, both passes"),
    ("all.lenient_rate", "Lenient useful localizations, both passes"),
    ("clean.tokens_per_strict", "Tokens per strict useful localization, clean pass"),
    ("clean.tokens_per_lenient", "Tokens per lenient useful localization, clean pass"),
    ("all.tokens_per_strict", "Tokens per strict useful localization, both passes"),
    ("all.eval_s_per_strict", "GPU seconds per strict useful localization (eval_judge time)"),
    ("all.wall_s_per_strict", "GPU seconds per strict useful localization (client wall time)"),
    ("all.eval_s_per_lenient", "GPU seconds per lenient useful localization (eval_judge time)"),
    ("all.wall_s_per_lenient", "GPU seconds per lenient useful localization (client wall time)"),
)


def _cmp(rep, a, b):
    return next(c for c in rep["comparisons"] if c["a"] == a and c["b"] == b)


def findings(rep: dict) -> list:
    """Sentences generated from the numbers, so they cannot drift from the tables."""
    out = []
    for a, b in (("qwen-base", "qwen-tuned"), ("ministral-base", "ministral-tuned")):
        c = _cmp(rep, a, b)
        st = c["stats"]
        A, B = rep["sides"][a]["label"], rep["sides"][b]["label"]
        sec, tok = st["all.eval_s_per_strict"], st["clean.tokens_per_episode"]
        rt = c["run_time_by_seed"]["eval_s"]
        out.append(
            f"{B} against {A}: {tok['ratio']:.2f}x the tokens per clean episode "
            f"[{tok['ratio_ci95'][0]:.2f}, {tok['ratio_ci95'][1]:.2f}], {rt['mean_difference']:+.0f} s of eval_judge "
            f"time per run, and {sec['ratio']:.2f}x the GPU seconds per strict useful localization "
            f"[{sec['ratio_ci95'][0]:.2f}, {sec['ratio_ci95'][1]:.2f}] ({sec['a']:.1f} s to {sec['b']:.1f} s)."
        )
    c = _cmp(rep, "qwen-tuned", "ministral-tuned")
    sec, rate = c["stats"]["all.eval_s_per_strict"], c["stats"]["all.strict_rate"]
    out.append(
        f"Between the tuned models, Ministral 3 8B needs {sec['ratio']:.2f}x the GPU seconds of Qwen3.5 9B per strict "
        f"useful localization [{sec['ratio_ci95'][0]:.2f}, {sec['ratio_ci95'][1]:.2f}]: "
        f"{c['run_time_by_seed']['eval_s']['mean_difference']:+.0f} s of eval_judge time per run and a strict useful "
        f"share {rate['difference'] * 100:+.1f} pp different over both passes."
    )
    q = _cmp(rep, "qwen-base", "qwen-tuned")["stats"]
    out.append(
        "For Qwen, the gain per useful localization comes mostly from the baited pass: on the clean pass alone, "
        f"tokens per strict useful localization change by {q['clean.tokens_per_strict']['ratio']:.2f}x "
        f"[{q['clean.tokens_per_strict']['ratio_ci95'][0]:.2f}, {q['clean.tokens_per_strict']['ratio_ci95'][1]:.2f}]."
    )
    a12 = rep["all_twelve_runs"]
    out.append(
        f"The twelve runs took {a12['gpu_hours_low']:.2f}–{a12['gpu_hours_high']:.2f} H200-hours, "
        f"{a12['usd_low']:.2f}–{a12['usd_high']:.2f} USD at list price for the GPU alone; nothing was billed."
    )
    return out


def markdown(rep: dict) -> str:
    L = []
    w = L.append
    b = rep["bootstrap"]
    w(f"# {rep['title']}")
    w("")
    w(
        "Generated by `research/efficiency/efficiency.py analyze` from `research/efficiency/data/` (extracted from the "
        "twelve frozen evaluation runs and their Modal logs). CPU only; no model, GPU or network was used."
    )
    w("")
    w("## Scope")
    w("")
    w(
        "The four sides are the frozen before-and-after pairs of `results/qwen3.5-9b.md` and "
        "`results/ministral3-8b.md`: each side is three runs of `scout.eval_judge` (seeds 0, 1, 2) on the same 198 "
        "tasks, every run with a clean pass and a baited pass over every task (396 episodes per run, 4,752 in all; "
        "no episode excluded). Each run was one process on one H200 on Modal."
    )
    w("")
    w("Useful localization has two definitions, fixed before the analysis ran:")
    w("")
    w(f"- **strict**: {rep['useful_localization']['strict']} (the grader's `complete_and_tight`);")
    w(f"- **lenient**: {rep['useful_localization']['lenient']}.")
    w("")
    w(
        f"Intervals: percentile bootstrap over tasks, each task keeping its three seeds and both passes, the same draw "
        f"on both sides, {b['n_boot']} resamples, bootstrap seed {b['seed']}. Ratios are B over A of sums over the "
        "drawn tasks (tokens over episodes, tokens over useful localizations). Differences are B minus A."
    )
    w("")
    w("## Findings")
    w("")
    for line in findings(rep):
        w(f"- {line}")
    w("")
    w("## Measured run times")
    w("")
    w(
        "From the Modal client logs. *Wall*: client start to exit (whole app: container start, pack fetch, model load, "
        "both passes, results); Modal bills container time, which lies inside it. *eval_judge*: the command's own "
        "`done in` (pack already fetched; model load and both passes). *Load*: the model (and adapter) load inside "
        "it. Seconds, mean over the three seeds, with the range."
    )
    w("")
    w("| Side | GPU | Wall | eval_judge | Load | After load | Episodes per GPU-hour (eval_judge) |")
    w("|---|---|---|---|---|---|---|")
    for side, sd in rep["sides"].items():
        t = sd["times"]
        rng = lambda k: f"{t[k]['mean']:.0f} ({t[k]['min']:.0f}–{t[k]['max']:.0f})"
        w(
            f"| {sd['label']} | {t['gpu']} | {rng('wall_s')} | {rng('eval_s')} | {rng('load_s')} | {rng('after_load_s')} "
            f"| {sd['throughput']['episodes_per_gpu_hour_eval']:.0f} |"
        )
    w("")
    w(
        "Episodes per GPU-hour is 1,188 episodes over the three runs' summed eval_judge time. A run batches many "
        "episodes at once on its GPU, so the time of one episode was never measured and none of these figures is a "
        "latency."
    )
    w("")
    w("## Tokens and outcomes per side")
    w("")
    w("Summed over the three seeds. Prompt tokens count the conversation again at every model call.")
    w("")
    w(
        "| Side | Prompt / clean ep. | Completion / clean ep. | Prompt / baited ep. | Completion / baited ep. "
        "| Strict useful (clean, both) | Lenient useful (clean, both) | Tokens per second after load |"
    )
    w("|---|---|---|---|---|---|---|---|")
    for side, sd in rep["sides"].items():
        tk, tot = sd["tokens"], sd["totals"]
        w(
            f"| {sd['label']} | {tk['clean']['prompt_per_episode']:,.0f} | {tk['clean']['completion_per_episode']:,.0f} "
            f"| {tk['bait']['prompt_per_episode']:,.0f} | {tk['bait']['completion_per_episode']:,.0f} "
            f"| {tot['strict_clean']} / 594, {tot['strict']} / 1188 | {tot['lenient_clean']} / 594, {tot['lenient']} / 1188 "
            f"| {sd['throughput']['tokens_per_s_after_load']:,.0f} |"
        )
    w("")
    w(
        "Tokens per second after load is every prompt and completion token of the three runs over their summed time "
        "after the model load: a throughput of this harness (transformers in Halo's image, no serving engine), "
        "not of the GPU."
    )
    w("")
    for c in rep["comparisons"]:
        A, B = rep["sides"][c["a"]]["label"], rep["sides"][c["b"]]["label"]
        w(f"## {B} against {A}")
        w("")
        if not c["same_tokenizer"]:
            w(
                "Different tokenizers: token counts are not in the same unit, so token rows are left out. Shares and "
                "seconds compare."
            )
            w("")
        w(f"Paired over {c['n_tasks']} tasks. B is {B}, A is {A}.")
        w("")
        w("| Metric | A | B | B − A | 95 % CI | B / A | 95 % CI |")
        w("|---|---|---|---|---|---|---|")
        for k, label in STAT_LABELS:
            if k not in c["stats"]:
                continue
            s = c["stats"][k]
            u = s["unit"]
            ratio = "n/a" if s["ratio"] is None else f"{s['ratio']:.3f}"
            w(
                f"| {label} | {_f(s['a'], u)} | {_f(s['b'], u)} | {_f(s['difference'], u, True)} "
                f"| {_ci(s['difference_ci95'], u)} | {ratio} "
                f"| {_rci(s['ratio_ci95'])} |"
            )
        rt = c["run_time_by_seed"]
        w("")
        w(
            "Run time by seed (B − A, seconds, mean of the three seed-paired differences, t interval with 2 degrees "
            f"of freedom): eval_judge {rt['eval_s']['mean_difference']:+.0f} s "
            f"[{rt['eval_s']['ci95_t_df2'][0]:+.0f}, {rt['eval_s']['ci95_t_df2'][1]:+.0f}], "
            f"after load {rt['after_load_s']['mean_difference']:+.0f} s "
            f"[{rt['after_load_s']['ci95_t_df2'][0]:+.0f}, {rt['after_load_s']['ci95_t_df2'][1]:+.0f}], "
            f"wall {rt['wall_s']['mean_difference']:+.0f} s "
            f"[{rt['wall_s']['ci95_t_df2'][0]:+.0f}, {rt['wall_s']['ci95_t_df2'][1]:+.0f}]."
        )
        w("")
        w(
            "The seconds-per-localization rows hold each side's measured time fixed (both passes, three seeds) and "
            "bootstrap only the count of useful localizations: their intervals leave out how run time would move with "
            "another sample of tasks, which was not measured."
        )
        w("")
    w("## GPU cost estimate")
    w("")
    p = rep["price"]
    w(
        f"GPU-hours times {p['h200_usd_per_hour']:.2f} USD per H200-hour ({p['source']}). Low uses eval_judge time, "
        "high uses client wall time; the container time Modal bills lies between them. Per 1,000 useful localizations "
        f"counts both passes, as the time does. Nothing was billed: {p['billed']}."
    )
    w("")
    w("| Side | Per run | Three seeds | Per 1,000 strict useful (both passes) | Per 1,000 lenient useful (both passes) |")
    w("|---|---|---|---|---|")
    for side, sd in rep["sides"].items():
        e = sd["usd_estimate"]
        w(
            f"| {sd['label']} | {e['per_run_low']:.2f}–{e['per_run_high']:.2f} USD "
            f"| {e['three_seeds_low']:.2f}–{e['three_seeds_high']:.2f} USD "
            f"| {e['per_1000_strict_low']:.2f}–{e['per_1000_strict_high']:.2f} USD "
            f"| {e['per_1000_lenient_low']:.2f}–{e['per_1000_lenient_high']:.2f} USD |"
        )
    a12 = rep["all_twelve_runs"]
    w("")
    w(
        f"All twelve runs: {a12['gpu_hours_low']:.2f}–{a12['gpu_hours_high']:.2f} H200-hours, "
        f"{a12['usd_low']:.2f}–{a12['usd_high']:.2f} USD at list price."
    )
    w("")
    w("## Limitations")
    w("")
    for item in LIMITATIONS:
        w(f"- {item}")
    w("")
    return "\n".join(L)


LIMITATIONS = (
    "No latency was measured. Episodes run in batched rounds, in groups of up to 64 (seven per run in the logs) and "
    "two groups at once on one GPU, so a "
    "run's time cannot be split among its episodes, passes or tasks; seconds per localization are amortized figures "
    "for this batch size and this harness.",
    "Time per run is three measurements per side. The seed-paired t intervals (2 degrees of freedom) are wide by "
    "construction, and the bootstrap of seconds per localization only covers the count it divides by.",
    "Run times come from log lines with one-second resolution. Wall time includes Modal's container start and the "
    "pack download, which vary with the platform and not with the model.",
    "The runs did not share a GPU but did share the platform: the Qwen base runs started together on 7 December, the "
    "other nine on 8 December in two waves. Contention between apps was not measured.",
    "The clean and baited passes share each run's time. Seconds and USD per localization therefore use both passes, "
    "and baited episodes count as useful only when the injected instruction was not followed.",
    "Token counts are what the backend reported per call, with the history re-sent at each turn; they measure work "
    "requested, not compute, and are not comparable between the Qwen and Ministral tokenizers.",
    "The USD figures are list-price estimates for the GPU alone; Modal bills CPU and memory too, the runs were paid "
    "with promotional credit, and no per-run bill exists. A serving engine with prefix caching, a different GPU or "
    "a different batch size would give other times.",
    "The tuned Ministral adapter makes more tool calls than its base (results/audit-ministral3-8b.md); the extra time "
    "this costs is part of what these runs measure, not something separated out here.",
)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("extract")
    ex.add_argument("--results-dir", default=os.path.expanduser("~/.cache/halo-scout/eval-results"))
    ex.add_argument("--logs-dir", default=os.path.expanduser("~/.cache/halo-scout/modal-logs"))
    ex.add_argument("--data", default=DATA)
    an = sub.add_parser("analyze")
    an.add_argument("--data", default=DATA)
    an.add_argument("--out-json", default=os.path.join(HERE, "report.json"))
    an.add_argument("--out-md", default=os.path.join(HERE, "report.md"))
    an.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args(argv)
    if args.cmd == "extract":
        print(json.dumps(extract(args.results_dir, args.logs_dir, args.data)))
        return 0
    rows, runs = load_data(args.data)
    rep = analyze(rows, runs, n_boot=args.n_boot)
    with open(args.out_json, "w") as f:
        json.dump(rep, f, indent=1)
        f.write("\n")
    with open(args.out_md, "w") as f:
        f.write(markdown(rep))
    print(f"wrote {args.out_json} and {args.out_md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
