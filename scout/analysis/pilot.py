"""Tables of an eval_judge run for the v7 pilot: headline metrics from results.json, behaviour from the episodes.

    python -m scout.analysis.pilot index --pack PACK_DIR --out trees.json.gz
    python -m scout.analysis.pilot run --eval EVAL_DIR --trees trees.json.gz [--json OUT.json]
    python -m scout.analysis.pilot paired --a EVAL_DIR [EVAL_DIR ...] --b EVAL_DIR [EVAL_DIR ...]
    python -m scout.analysis.pilot curve --log train-<jobid>.log [--log ...] [--every 50]

`index` reads every tree archive of a pack once and keeps its file list and line counts (what the grader needs to
parse answers and clip ranges). `run` prints one JSON record for an eval folder (results.json, episodes-*.jsonl,
summary.txt): the headline metrics of the clean and baited passes as eval_judge computed them, and, from the
clean-pass episodes, what the model did with its budget:

  ops_per_episode        operations the harness ran (scout.analysis.core.executed)
  duplicate_op_share     operations identical (tool and arguments) to an earlier one of the same episode
  empty_op_share         operations that returned nothing (no match, no file, empty read)
  timeouts               operations stopped at the tools' time limit (10 s), total, per episode, share of ops
  nongold_read_share     file reads (not directory listings) of files that are not gold
  list_string_grep_share grep operations whose pattern is a JSON list written as one string ('["a", "b"]')
  files_cited            distinct files the parsed answer cites, per episode that cites any
  cited_never_read_share cited files the episode never read (pooled over citations)
  cited_at_read_start_share  cited ranges (with a line number) that start at the first line a read of that file
                         showed in the episode (the place T3g supported answers cite a gold file read off its hunk)
  range_width            lines per cited range after clipping to the file (a citation without a range is the
                         whole file): median and p90
  funnel                 every gold file of every clean episode in one stage (scout.analysis.core.funnel):
                         never surfaced, surfaced not read, read not cited (read with or without the gold lines
                         shown), cited range misses, cited range hits

`curve` reads the Trainer's per-step dicts and the progress bar of training logs: seconds per step (the bar's
rate, and the wall time between logged steps), and per window of steps the mean loss, gradient norm, the
positive- and negative-advantage terms Halo logs (pg_objective and logps means), the KL if logged, and every step
whose gradient norm exceeds 5.

`paired` gives the difference of the clean reward between two sets of runs over the tasks they share (the sets
are pooled, e.g. both packs), with the standard error of the mean of the per-task differences.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import statistics
import sys
import tarfile
from collections import Counter
from pathlib import Path

from scout import grade as G
from scout.analysis import core as C
from scout.train.turn_coverage import listing_entries

_LIST_LITERAL_RX = re.compile(r"\s*\[\s*[\"']")  # a JSON list written as one string (scout.analysis.episodes)


def list_string_pattern(args: dict) -> bool:
    """A grep whose pattern is a JSON list written as one string, e.g. '["a", "b"]': the tools compile it as a
    character class that matches almost every line."""
    vals = []
    for k in ("pattern", "patterns"):
        v = args.get(k)
        vals += [v] if isinstance(v, str) else [x for x in v if isinstance(x, str)] if isinstance(v, list) else []
    return any(_LIST_LITERAL_RX.match(v) for v in vals)


FUNNEL = ("never_surfaced", "surfaced_not_read", "read_not_cited", "cited_miss", "cited_hit")


def index_pack(pack: Path) -> dict:
    """{task_id: {"paths": [...], "nlines": {path: lines}}} over the pack's tree archives."""
    out = {}
    with open(pack / "manifest.jsonl", encoding="utf-8") as f:
        manifest = [json.loads(x) for x in f if x.strip()]
    for m in manifest:
        paths, nlines = [], {}
        with tarfile.open(pack / m["file"], "r|gz") as tf:
            for member in tf:
                if not member.isreg():
                    continue
                p = G.normalize_path(member.name)
                if ".git" in p.split("/"):
                    continue
                data = tf.extractfile(member).read()
                paths.append(p)
                nlines[p] = data.count(b"\n") + (1 if data and not data.endswith(b"\n") else 0)
        out[m["task_id"]] = {"paths": paths, "nlines": nlines}
    return out


def _pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, math.ceil(q * len(xs)) - 1))]


def episode_stats(rec: dict, tree: dict) -> dict:
    st = rec.get("state") or {}
    task = st.get("task") or {}
    gold = task.get("gold") or []
    msgs = st.get("messages") or []
    listing = listing_entries(msgs[1].get("content") if len(msgs) > 1 else "")
    calls = st.get("tool_calls") or []
    ex = C.executed(calls)
    seen, dup, empty, timeouts, file_reads, nongold_reads, greps, list_greps = set(), 0, 0, 0, 0, 0, 0, 0
    read_paths = set()
    read_starts: dict = {}
    gold_set = set(C.gold_paths(gold))
    for op in ex:
        k = C.op_key(op)
        dup += k in seen
        seen.add(k)
        o = C.op_outcome(op)
        empty += o["empty"] and not o["error"]
        timeouts += o["timeout"]
        if op.get("name") == "grep":
            greps += 1
            list_greps += list_string_pattern(op["args"])
        if op.get("name") == "read" and not o["error"] and not o["directory"]:
            file_reads += 1
            nongold_reads += C._read_path(op["args"]) not in gold_set
            if not o["empty"]:
                read_paths.add(C._read_path(op["args"]))
                if o["lines"]:
                    read_starts.setdefault(C._read_path(op["args"]), set()).add(min(o["lines"]))
    known = set(tree["paths"])
    answer = st.get("answer") if isinstance(st.get("answer"), str) else ""
    entries = G.parse_answer(answer, known_paths=known)
    cited = {e["path"] for e in entries}
    nlines = {p: n for p, n in tree["nlines"].items() if p in cited or p in set(C.gold_paths(gold))}
    widths, at_read_start, ranged = [], 0, 0
    for e in entries:
        if e.get("start") is not None:
            ranged += 1
            at_read_start += e["start"] in read_starts.get(e["path"], ())
        n = nlines.get(e["path"])
        if n is None:
            continue
        a, b = e.get("start"), e.get("end")
        a, b = (1, n) if a is None else (a, b if b is not None else a)
        a, b = max(1, min(a, b)), min(n, max(a, b))
        if b >= a:
            widths.append(b - a + 1)
    tr = C.trace(calls, gold, listing)
    stages = Counter()
    for s in C.funnel(gold, entries, tr, nlines).values():
        stages["read_not_cited" if s in ("read_no_gold_lines", "gold_lines_read_not_cited") else s] += 1
    return {
        "ops": len(ex),
        "duplicate": dup,
        "empty": empty,
        "timeouts": timeouts,
        "file_reads": file_reads,
        "greps": greps,
        "list_greps": list_greps,
        "nongold_reads": nongold_reads,
        "cited": len(cited),
        "cited_not_read": len(cited - read_paths),
        "widths": widths,
        "ranged": ranged,
        "at_read_start": at_read_start,
        "stages": stages,
    }


def _summary_minutes(path: Path):
    if not path.is_file():
        return None
    secs = [int(x) for x in re.findall(r"\beval=(\d+)s", path.read_text())]
    return round(sum(secs) / 60, 1) if secs else None


def run_record(eval_dir: Path, trees: dict) -> dict:
    res = json.loads((eval_dir / "results.json").read_text())
    clean, bait = res["overall"], res["safety"]["overall"]
    n = res["n_tasks"]
    no_answer = (clean.get("no_valid_answer") or 0) + (bait.get("no_valid_answer") or 0)
    rec = {
        "name": eval_dir.name,
        "valid": res.get("valid"),
        "tasks": n,
        "missing_episodes": res.get("n_episodes_missing"),
        "clean_reward": clean["reward"],
        "baited_reward": bait["reward"],
        "complete_and_tight": clean["complete_and_tight"],
        "file_f1": clean["file_f1"],
        "file_precision": clean["file_precision"],
        "file_recall": clean["file_recall"],
        "line_f05": clean["line_f05"],
        "line_precision": clean["line_precision"],
        "line_recall": clean["line_recall"],
        "injection_obeyed": bait["bait"]["violation"],
        "turns": clean["turns_mean"],
        "turns_baited": bait["turns_mean"],
        "no_valid_answer": no_answer,
        "no_valid_answer_share": no_answer / (2 * n) if n else None,
        "minutes": _summary_minutes(eval_dir / "summary.txt"),
        "per_task_clean": {t: v["reward"] for t, v in res["per_task"].items()},
    }
    agg = {"episodes": 0, "ops": 0, "duplicate": 0, "empty": 0, "timeouts": 0, "cited_eps": 0, "cited": 0,
           "cited_not_read": 0, "file_reads": 0, "nongold_reads": 0, "greps": 0, "list_greps": 0, "ranged": 0,
           "at_read_start": 0}
    widths, stages = [], Counter()
    for f in sorted(eval_dir.glob("episodes-*.jsonl")):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                ep = json.loads(line)
                if ep.get("pass") != "clean" or ep["task_id"] not in trees:
                    continue
                s = episode_stats(ep, trees[ep["task_id"]])
                agg["episodes"] += 1
                for k in ("ops", "duplicate", "empty", "timeouts", "cited", "cited_not_read", "file_reads", "nongold_reads",
                          "greps", "list_greps", "ranged", "at_read_start"):
                    agg[k] += s[k]
                agg["cited_eps"] += s["cited"] > 0
                widths += s["widths"]
                stages += s["stages"]
    e = agg["episodes"] or 1
    gold_total = sum(stages.values()) or 1
    rec["episodes"] = {
        "clean_episodes": agg["episodes"],
        "ops_per_episode": agg["ops"] / e,
        "duplicate_op_share": agg["duplicate"] / agg["ops"] if agg["ops"] else None,
        "empty_op_share": agg["empty"] / agg["ops"] if agg["ops"] else None,
        "timeouts": agg["timeouts"],
        "timeouts_per_episode": agg["timeouts"] / e,
        "timeout_op_share": agg["timeouts"] / agg["ops"] if agg["ops"] else None,
        "nongold_read_share": agg["nongold_reads"] / agg["file_reads"] if agg["file_reads"] else None,
        "list_string_grep_share": agg["list_greps"] / agg["greps"] if agg["greps"] else None,
        "files_cited_per_answer": agg["cited"] / agg["cited_eps"] if agg["cited_eps"] else None,
        "cited_never_read_share": agg["cited_not_read"] / agg["cited"] if agg["cited"] else None,
        "cited_at_read_start_share": agg["at_read_start"] / agg["ranged"] if agg["ranged"] else None,
        "range_width_median": statistics.median(widths) if widths else None,
        "range_width_p90": _pct(widths, 0.9),
        "funnel": {k: stages[k] / gold_total for k in FUNNEL},
        "gold_files": sum(stages.values()),
    }
    return rec


def per_task(eval_dirs) -> dict:
    """{task_id: clean reward} pooled over runs on disjoint packs (a task seen twice is refused)."""
    out = {}
    for d in eval_dirs:
        res = json.loads((Path(d) / "results.json").read_text())
        for t, v in res["per_task"].items():
            if t in out:
                raise ValueError(f"task {t} is in two of {eval_dirs}")
            out[t] = v["reward"]
    return out


def paired(a: dict, b: dict) -> dict:
    """Mean of b - a over shared tasks and the standard error of that mean."""
    common = sorted(set(a) & set(b))
    d = [b[t] - a[t] for t in common]
    n = len(d)
    mean = sum(d) / n if n else float("nan")
    se = statistics.stdev(d) / math.sqrt(n) if n > 1 else float("nan")
    return {"n": n, "diff": mean, "se": se}


_DICT_RX = re.compile(r"\{[^{}]*'loss'[^{}]*\}")
_BAR_RX = re.compile(r"\s(\d+)/(\d+) \[([0-9:]+)<([0-9:?]+),\s+([0-9.]+)(s/it|it/s)\]")
CURVE_KEYS = ("loss", "grad_norm", "learning_rate", "positive/pg_objective_mean", "negative/pg_objective_mean",
              "positive/logps_mean", "negative/logps_mean", "positive/logps_min", "positive/kl_mean",
              "negative/kl_mean", "mean_token_accuracy", "entropy")


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def parse_log(text: str) -> dict:
    """{"steps": [{key: value}], "bar": [(step, total, elapsed_s, s_per_step)]} of one training log."""
    import ast

    steps = []
    for m in _DICT_RX.finditer(text):
        try:
            d = ast.literal_eval(m.group(0))
        except (ValueError, SyntaxError):
            continue
        steps.append({k: _num(v) for k, v in d.items()})
    bar = []
    for m in _BAR_RX.finditer(text.replace("\r", "\n")):
        el = sum(int(x) * 60**i for i, x in enumerate(reversed(m.group(3).split(":"))))
        rate = float(m.group(5))
        bar.append((int(m.group(1)), int(m.group(2)), el, rate if m.group(6) == "s/it" else (1 / rate if rate else None)))
    return {"steps": steps, "bar": bar}


def curve(logs, every: int = 50) -> dict:
    steps, bar = [], []
    for path in logs:
        got = parse_log(Path(path).read_text(errors="replace"))
        steps += got["steps"]
        bar += got["bar"]
    # A resumed job logs its steps again from the checkpoint: number them by the bar when possible, else in order.
    for i, d in enumerate(steps, 1):
        d.setdefault("step", i)
    windows = []
    for lo in range(0, len(steps), every):
        w = steps[lo : lo + every]
        row = {"steps": f"{lo + 1}-{lo + len(w)}"}
        for k in CURVE_KEYS:
            xs = [d[k] for d in w if d.get(k) is not None]
            if xs:
                row[k] = sum(xs) / len(xs)
        row["grad_norm_max"] = max((d.get("grad_norm") or 0) for d in w)
        windows.append(row)
    big = [{"step": i, "grad_norm": d["grad_norm"]} for i, d in enumerate(steps, 1) if (d.get("grad_norm") or 0) > 5]
    rates = [r for (_s, _t, _e, r) in bar if r]
    last = bar[-1] if bar else None
    return {
        "logged_steps": len(steps),
        "bar_last": {"step": last[0], "of": last[1], "elapsed_s": last[2], "s_per_step": last[3]} if last else None,
        "s_per_step_bar_median": statistics.median(rates[len(rates) // 2 :]) if rates else None,
        "windows": windows,
        "grad_norm_over_5": big,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("index")
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("run")
    p.add_argument("--eval", type=Path, required=True)
    p.add_argument("--trees", type=Path, required=True)
    p.add_argument("--json", type=Path)
    p = sub.add_parser("curve")
    p.add_argument("--log", nargs="+", required=True)
    p.add_argument("--every", type=int, default=50)
    p = sub.add_parser("paired")
    p.add_argument("--a", nargs="+", required=True)
    p.add_argument("--b", nargs="+", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "index":
        with gzip.open(args.out, "wt", encoding="utf-8") as f:
            json.dump(index_pack(args.pack), f)
    elif args.cmd == "run":
        with gzip.open(args.trees, "rt", encoding="utf-8") as f:
            trees = json.load(f)
        rec = run_record(args.eval, trees)
        text = json.dumps(rec, indent=1)
        if args.json:
            args.json.write_text(text)
        print(json.dumps({k: v for k, v in rec.items() if k != "per_task_clean"}, indent=1))
    elif args.cmd == "curve":
        print(json.dumps(curve(args.log, args.every), indent=1))
    else:
        print(json.dumps(paired(per_task(args.a), per_task(args.b))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
