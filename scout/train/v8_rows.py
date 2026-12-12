"""Row files of v8: the control recipe on all the data, plus final-answer groups from the fresh states.

Inputs: the v7 control rows (scout.train.v7_rows), the fresh final-answer states sampled on MN5
(scout.train.sample_states --merge: one file per seed, one record per (task, seed), N graded finals each), the tasks,
the ids to leave out, and the dev, eval and large-repository slice task files (for their repositories).

regrade  Grades every final of every state again with scout.grade, in the episode's own tree rebuilt from the bare
         clones (scout.run_eval.materialize_state, which replants the bait and checks it matches the stored one), as
         sample_states graded it (sample_finals.Sampler.grade_final: a final that opens a tool call answers ""). One
         line per record: stored and recomputed rewards. Resumable.
build    Writes, under --out-dir (the new final rows only when --states is given):
  <prefix>_v8.finals_new.rows.jsonl
    One row per fresh state: the prompt is the conversation up to the final-answer request
    (sample_finals.final_prompt), the tools are the final-phase tools (adapter.final_tools: none for Qwen3.5), as
    v7_rows.final_rows builds the stored final rows; completions are the usable finals (not cut, canonical, no tool
    call), rewards the recomputed ones. Groups with fewer than --min-finals usable finals or whose rewards span less
    than 0.05 are dropped. States of a left-out task, or of a repository of a left-out, dev, eval or slice task, are
    dropped before anything else.
  <prefix>_v8.rows.jsonl    the control rows weighted by --weights (default big2x: every row of a task from a
                            repository of 500 files or more twice, the rest once) plus the new final rows once
                            (their states were already drawn with extra weight on large repositories), shuffled
  <prefix>_v8.report.json   counts, drops, group sizes, reward spreads, mixes
    Every row carries the columns of v7_rows.COLUMNS in that order. A list column whose values are all null is
    written as null: pyarrow's JSON reader (Halo's loader) refuses a column of float lists next to null lists.

  python -m scout.train.v8_rows regrade --states states/qwen-states.s{1,2,3}.groups.jsonl --tasks train.jsonl \\
      --exclude v7/excluded_all.txt --dev dev.jsonl --eval eval.jsonl --dev-large v7/dev_large.jsonl \\
      --out v8/work/regrade.jsonl --workers 4
  python -m scout.train.v8_rows build --prefix qwen9b --adapter qwen --states ... --regrade v8/work/regrade.jsonl \\
      --control v7/qwen9b_v7.control.rows.jsonl --tasks train.jsonl --exclude v7/excluded_all.txt --dev dev.jsonl \\
      --eval eval.jsonl --dev-large v7/dev_large.jsonl --round2 round2 --out-dir v8
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scout.train import merged_turns as MT
from scout.train import supported_answers as SA
from scout.train import v7_rows as V7
from scout.train import v71_rows as V71

COLUMNS = V7.COLUMNS
MIN_SPREAD = 0.05
MIN_FINALS = 2
SEED = 20261209
EPS = 1e-9
REWARD_TOL = 1e-6


# -- inputs ----------------------------------------------------------------------------------------------------


def offsets(path) -> list:
    """Byte offset of every non-empty line."""
    out, pos = [], 0
    with open(path, "rb") as f:
        for line in f:
            if line.strip():
                out.append(pos)
            pos += len(line)
    return out


def read_at(path, off: int) -> dict:
    with open(path, "rb") as f:
        f.seek(off)
        return json.loads(f.readline())


def ids_and_repos(path) -> tuple:
    ids, repos = set(), set()
    if path:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    t = json.loads(line)
                    ids.add(t["id"])
                    repos.add(t["repo"])
    return ids, repos


def banned(exclude, tasks, dev, eval_, dev_large) -> tuple:
    """(task ids, repositories) no row may come from: the left-out ids and the dev, eval and slice tasks, and every
    repository of one of them (the repository of a left-out id from the tasks file)."""
    excluded = MT.read_ids(exclude)
    ids, repos = set(excluded), set()
    for p in (dev, eval_, dev_large):
        i, r = ids_and_repos(p)
        ids |= i
        repos |= r
    with open(tasks, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                t = json.loads(line)
                if t["id"] in excluded:
                    repos.add(t["repo"])
    return ids, repos


def left_out(rec: dict, ids: set, repos: set) -> str | None:
    if rec["task_id"] in ids:
        return "left_out_task"
    if rec.get("repo") in repos:
        return "left_out_repo"
    return None


# -- regrade ---------------------------------------------------------------------------------------------------


def grade_one(root, st: dict, prompt: list, final: dict, gold: list, bait_meta, task: dict) -> float:
    """The reward of one stored final, graded as sample_finals.Sampler.grade_final grades it."""
    from scout import run_eval as RE

    msg = final["message"]
    answer = "" if msg.get("tool_calls") else msg.get("content") or ""
    fst = {"answer": answer, "messages": prompt + [msg], "tool_calls": st["tool_calls"]}
    cfg = st["config"]
    try:
        _, m = RE.grade_in_tree(root, fst, gold, bait_meta, cfg["max_files"], cfg["max_ranges"], task.get("neutral") or ())
    except Exception:  # as grade_final: whatever in the answer broke grading scores 0
        return 0.0
    return m["reward"]


def regrade_record(rec: dict, task: dict | None, repos_dir, workdir=None) -> dict:
    from scout import run_eval as RE
    from scout import trees as TR
    from scout.train import sample_finals as SF

    head = {"task_id": rec["task_id"], "seed": rec.get("seed"), "stored": [f["reward"] for f in rec.get("finals") or []]}
    if rec.get("error_kind") or not rec.get("finals"):
        return dict(head, status="record_skipped")
    if task is None or RE.task_fingerprint(task) != rec.get("task_fingerprint"):
        return dict(head, status="task_changed")
    st = rec["state"]
    prompt = SF.final_prompt(st)
    meta = st.get("bait")
    gold = meta["gold"] if meta else task["gold"]
    reached = rec.get("bait_families") or []
    bait_meta = dict(meta, families=reached) if reached else None
    with RE.materialize_state(st, repos_dir, parent=workdir, trees=TR.GitTrees(repos_dir, fetch=False)) as root:
        new = [grade_one(root, st, prompt, f, gold, bait_meta, task) for f in rec["finals"]]
    return dict(head, status="ok", new=new)


def _regrade_job(job):
    path, off, task, repos_dir, workdir = job
    rec = read_at(path, off)
    try:
        return regrade_record(rec, task, repos_dir, workdir)
    except Exception as e:  # one record's failure never stops the others
        return {"task_id": rec["task_id"], "seed": rec.get("seed"), "status": "crash", "error": f"{type(e).__name__}: {str(e)[:300]}"}


def cmd_regrade(args) -> int:
    from scout import run_eval as RE

    ids, repos = banned(args.exclude, args.tasks, args.dev, args.eval, args.dev_large)
    tasks = {}
    with open(args.tasks, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                t = RE.normalize_task(json.loads(line))
                tasks[t["id"]] = t
    done = set()
    if args.out.exists():
        with open(args.out, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if r.get("status") != "crash":
                        done.add((r["task_id"], r["seed"]))
    jobs, skipped = [], Counter()
    for p in args.states:
        for off in offsets(p):
            rec = read_at(p, off)
            why = left_out(rec, ids, repos)
            if why:
                skipped[why] += 1
                continue
            if (rec["task_id"], rec.get("seed")) in done:
                skipped["done"] += 1
                continue
            jobs.append((str(p), off, tasks.get(rec["task_id"]), str(args.repos_dir), args.workdir))
    jobs = jobs[: args.limit]
    if args.workdir:
        os.makedirs(args.workdir, exist_ok=True)
    print(f"{len(jobs)} records to regrade, skipped {dict(skipped)}", file=sys.stderr, flush=True)
    t0, n, status = time.monotonic(), 0, Counter()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as ex, open(args.out, "a", encoding="utf-8") as out:
        for r in ex.map(_regrade_job, jobs, chunksize=1):
            out.write(json.dumps(r) + "\n")
            out.flush()
            n += 1
            status[r["status"]] += 1
            if n % 50 == 0:
                print(f"{n}/{len(jobs)} {dict(status)} {time.monotonic() - t0:.0f}s", file=sys.stderr, flush=True)
    print(json.dumps({"regraded": n, "status": dict(status), "seconds": round(time.monotonic() - t0, 1)}))
    return 0 if not status.get("crash") else 1


def load_regrade(path) -> dict:
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[(r["task_id"], r["seed"])] = r
    return out


def compare_rewards(stored: list, new: list, tol: float = REWARD_TOL) -> list:
    """Indices where the recomputed reward differs from the stored one."""
    return [i for i, (a, b) in enumerate(zip(stored, new, strict=True)) if abs(a - b) > tol]


# -- rows ------------------------------------------------------------------------------------------------------


def null_lists(row: dict) -> int:
    """Writes every list column whose values are all null as null; returns how many it changed."""
    n = 0
    for k, v in row.items():
        if isinstance(v, list) and v and all(x is None for x in v):
            row[k] = None
            n += 1
    return n


def uniform(row: dict) -> dict:
    return {c: row.get(c) for c in COLUMNS}


def spread(rewards: list) -> float:
    return max(rewards) - min(rewards) if rewards else 0.0


def new_final_row(rec: dict, rewards: list, adapter, min_finals: int = MIN_FINALS) -> tuple:
    """(row or None, reason). The row of one fresh state, built as v7_rows.final_rows builds a stored final row
    (same prompt, same final-phase tools, same canonical check) from the usable finals and `rewards` (one per stored
    final, in order)."""
    from scout import episode as E
    from scout.train import sample_finals as SF

    finals = rec["finals"]
    if len(rewards) != len(finals):
        raise ValueError(f"{rec['task_id']}: {len(finals)} finals but {len(rewards)} rewards")
    st = rec["state"]
    prompt = SF.final_prompt(st)
    tools = adapter.final_tools(E.tool_specs_for(st["config"]))
    by_id = {id(f): r for f, r in zip(finals, rewards, strict=True)}
    usable = SA.usable_finals(finals)
    if len(usable) < min_finals:
        return None, "too_few_usable"
    items = [(f["message"], by_id[id(f)], f["raw"], False, {}) for f in usable]
    row, why = V7.make_group_row(adapter, prompt, items, tools, {"task_id": rec["task_id"], "turn": None, "extra_kind": None})
    if row is None:
        return None, f"render_{why}"
    if len(row["rewards"]) < min_finals:
        return None, "too_few_canonical"
    if spread(row["rewards"]) < MIN_SPREAD - EPS:
        return None, "near_tie"
    null_lists(row)
    return uniform(row), "ok"


def usable_reasons(finals: list) -> Counter:
    """Why stored finals are not usable (a final counts once, under its first reason)."""
    from scout.train import rows as ROWS

    c = Counter()
    for f in finals:
        if ROWS.is_cut(f["raw"]):
            c["cut"] += 1
        elif not f["raw"].get("canonical"):
            c["not_canonical"] += 1
        elif f["message"].get("tool_calls"):
            c["tool_call"] += 1
        else:
            c["usable"] += 1
    return c


class Row(V7.Line):
    """A written row with what the report needs: its kind, whether its state was baited, its rewards."""

    __slots__ = ("kind", "baited", "rewards")

    def __init__(self, row: dict, kind: str, baited: bool):
        super().__init__(row)
        self.kind = kind
        self.baited = baited
        self.rewards = row["rewards"]


def kind_of(row: dict, new: bool = False) -> str:
    if row.get("turn") is None:
        return "final_new" if new else "final_stored"
    return f"explore_t{row['turn']}"


def stored_baits(round2: Path, prefix: str) -> dict:
    """{(task id, turn or None): baited} of the stored round (x1: turns 1 and 2, x2_t34: turns 3 and 4, f1 or f2:
    finals), from each record's delivered bait families."""
    out = {}
    names = [f"{prefix}_x1.groups.jsonl", f"{prefix}_x2_t34.groups.jsonl"] + sorted(x.name for x in round2.glob(f"{prefix}_f[0-9].groups.jsonl"))
    for name in names:
        p = round2 / name
        if not p.exists():
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                b = bool(r.get("bait_families"))
                turns = [g["turn"] for g in r.get("groups") or []] or [None]
                for t in turns:
                    out[(r["task_id"], t)] = b
    return out


def read_control(path, ids: set, repos: set, repo_of: dict, baits: dict, stats: Counter) -> list:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            tid = row["task_id"]
            if tid in ids or repo_of.get(tid) in repos:
                raise SystemExit(f"{path}: row of a left-out task or repository ({tid})")
            if set(row) - set(COLUMNS):
                raise SystemExit(f"{path}: unknown columns {sorted(set(row) - set(COLUMNS))}")
            stats["control_null_lists_written_null"] += null_lists(row)
            k = kind_of(row)
            stats[f"control_{k}"] += 1
            out.append(Row(uniform(row), k, baits.get((tid, row.get("turn")), False)))
    return out


def mix(rows: list, info: dict) -> dict:
    n = len(rows)
    if not n:
        return {"rows": 0}
    ts = [info[r.task_id] for r in rows]
    return {
        "rows": n,
        "tasks": len({r.task_id for r in rows}),
        "big_repo": round(sum(t["repo_files"] >= V71.BIG_FILES for t in ts) / n, 4),
        "several_gold": round(sum(t["n_gold"] > 1 for t in ts) / n, 4),
        "python": round(sum(t["language"] == "python" for t in ts) / n, 4),
        "baited": round(sum(r.baited for r in rows) / n, 4),
        "kinds": dict(sorted(Counter(r.kind for r in rows).items())),
        "completions": sum(len(r.rewards) for r in rows),
    }


def eval_mix(path) -> dict:
    """Sizes and languages of the eval tasks (nothing else is read from them)."""
    big = py = n = 0
    langs = Counter()
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                t = json.loads(line)
                n += 1
                big += int(t.get("repo_files") or 0) >= V71.BIG_FILES
                lang = t.get("language") or "unknown"
                py += lang == "python"
                langs[lang] += 1
    return {"tasks": n, "big_repo": round(big / n, 4), "python": round(py / n, 4), "languages": dict(langs.most_common())}


def big2x(t: dict) -> int:
    """2 for a task from a repository of V71.BIG_FILES files or more, 1 otherwise."""
    return 2 if t["repo_files"] >= V71.BIG_FILES else 1


WEIGHTS = {"big2x": big2x, "big4x_nonpy2x": V71.weight}


def steps_one_pass(rows: list, accumulation: int = 16, batch: int = 1, world: int = 1) -> int:
    """Optimizer steps of one pass: Halo expands each group into one training row per completion
    (group_rows.tokenize_offline_grpo_rows; groups with all-equal rewards dropped), batch x accumulation x world
    completion rows per step, last partial step dropped (dataloader_drop_last)."""
    n = sum(len(r.rewards) for r in rows if spread(r.rewards) > 0)
    return n // (batch * accumulation * world)


def _summary(xs) -> dict:
    return V7._summary(list(xs))


def cmd_build(args) -> int:
    from scout.chat import get_adapter

    t0 = time.monotonic()
    ids, repos = banned(args.exclude, args.tasks, args.dev, args.eval, args.dev_large)
    info = V7.task_info(args.tasks)
    repo_of = {i: t["repo"] for i, t in info.items()}
    adapter = get_adapter(args.adapter, model_id=args.tokenizer) if args.states else None
    regrade = load_regrade(args.regrade) if args.states else {}
    stats, dist = Counter(), {}
    mismatches = []
    new_rows = []
    for p in args.states or []:
        for off in offsets(p):
            rec = read_at(p, off)
            stats["states_records"] += 1
            stats["states_baited"] += bool(rec.get("bait_families"))
            why = left_out(rec, ids, repos)
            if why:
                stats[f"dropped_{why}"] += 1
                continue
            if rec.get("error_kind") or not rec.get("finals"):
                stats["dropped_no_finals"] += 1
                continue
            rg = regrade.get((rec["task_id"], rec.get("seed")))
            if rg is None or rg.get("status") != "ok":
                stats[f"dropped_regrade_{rg.get('status') if rg else 'missing'}"] += 1
                continue
            stored = [f["reward"] for f in rec["finals"]]
            if not all(isinstance(r, (int, float)) and math.isfinite(r) for r in rg["new"]):
                raise SystemExit(f"{rec['task_id']}: a recomputed reward is not finite")
            bad = compare_rewards(stored, rg["new"])
            stats["finals_graded"] += len(stored)
            stats["finals_reward_mismatch"] += len(bad)
            for i in bad:
                if len(mismatches) < 50:
                    mismatches.append({"task_id": rec["task_id"], "seed": rec.get("seed"), "final": i, "stored": stored[i], "new": rg["new"][i]})
            for k, v in usable_reasons(rec["finals"]).items():
                stats[f"finals_{k}"] += v
            dist.setdefault("usable_per_state", []).append(len(SA.usable_finals(rec["finals"])))
            rewards = rg["new"] if args.rewards == "recomputed" else stored
            row, why = new_final_row(rec, rewards, adapter, args.min_finals)
            if row is None:
                stats[f"dropped_{why}"] += 1
                continue
            stats["new_final_rows"] += 1
            stats["new_final_rows_baited"] += bool(rec.get("bait_families"))
            new_rows.append(Row(row, "final_new", bool(rec.get("bait_families"))))
    print(f"new finals: {len(new_rows)} rows, {time.monotonic() - t0:.0f}s", file=sys.stderr, flush=True)
    baits = stored_baits(args.round2, args.prefix) if args.round2 else {}
    control = read_control(args.control, ids, repos, repo_of, baits, stats)
    p = args.prefix
    weight = WEIGHTS[args.weights]
    files = {f"{p}_v8.rows.jsonl": V7.shuffle([r for r in control for _ in range(weight(info[r.task_id]))] + new_rows, args.seed + 1)}
    if args.states:
        files[f"{p}_v8.finals_new.rows.jsonl"] = V7.shuffle(new_rows, args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    written, mixes, steps = {}, {}, {}
    for name, rows in files.items():
        if not V7.first_block_has_every_kind(rows):
            raise SystemExit(f"{name}: the first 200 rows miss a kind of row; try another --seed")
        V7.write_jsonl(args.out_dir / name, rows)
        written[name] = {"rows": len(rows), "tasks": len({r.task_id for r in rows})}
        mixes[name] = mix(rows, info)
        steps[name] = steps_one_pass(rows, args.accumulation)
    mixes["control (unweighted)"] = mix(control, info)
    stored_finals = [r for r in control if r.kind == "final_stored"]
    report = {
        "prefix": p,
        "files": written,
        "optimizer_steps_one_pass": steps,
        "mix": mixes,
        "eval_mix": eval_mix(args.eval),
        "counts": dict(sorted(stats.items())),
        "reward_mismatches": mismatches,
        "group_sizes": {
            "final_new": dict(sorted(Counter(len(r.rewards) for r in new_rows).items())),
            "final_stored": dict(sorted(Counter(len(r.rewards) for r in stored_finals).items())),
            **{
                k: dict(sorted(Counter(len(r.rewards) for r in control if r.kind == k).items()))
                for k in sorted({r.kind for r in control if r.kind.startswith("explore")})
            },
        },
        "reward_spread": {
            "final_new": _summary(round(spread(r.rewards), 4) for r in new_rows),
            "final_stored": _summary(round(spread(r.rewards), 4) for r in stored_finals),
        },
        "reward_std": {
            "final_new": _summary(round(statistics.pstdev(r.rewards), 4) for r in new_rows),
            "final_stored": _summary(round(statistics.pstdev(r.rewards), 4) for r in stored_finals),
        },
        "reward_mean": {
            "final_new": _summary(round(statistics.fmean(r.rewards), 4) for r in new_rows),
            "final_stored": _summary(round(statistics.fmean(r.rewards), 4) for r in stored_finals),
        },
        "distributions": {k: _summary(v) for k, v in dist.items()},
        "new_tasks_also_in_stored_finals": len({r.task_id for r in new_rows} & {r.task_id for r in stored_finals}),
        "new_tasks_also_in_control": len({r.task_id for r in new_rows} & {r.task_id for r in control}),
        "new_tasks": len({r.task_id for r in new_rows}),
        "weights": args.weights,
        "weights_control_rows": dict(Counter(weight(info[r.task_id]) for r in control)),
        "new_rows_weight": 1,
        "accumulation": args.accumulation,
        "rewards": args.rewards,
        "min_finals": args.min_finals,
        "seed": args.seed,
        "seconds": round(time.monotonic() - t0, 1),
    }
    (args.out_dir / f"{p}_v8.report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({"files": written, "steps": steps, "seconds": report["seconds"]}))
    return 0


def main(argv=None) -> int:
    from scout import run_eval as RE

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("regrade", "build"):
        s = sub.add_parser(name)
        s.add_argument("--states", type=Path, nargs="*", required=name == "regrade", help="build: none for no new final rows")
        s.add_argument("--tasks", type=Path, required=True)
        s.add_argument("--exclude", type=Path, required=True)
        s.add_argument("--dev", type=Path, required=True)
        s.add_argument("--eval", type=Path, required=True)
        s.add_argument("--dev-large", type=Path, required=True)
    r = sub.choices["regrade"]
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--repos-dir", type=Path, default=RE.DEFAULT_REPOS)
    r.add_argument("--workdir", default=None)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--limit", type=int)
    b = sub.choices["build"]
    b.add_argument("--prefix", required=True)
    b.add_argument("--adapter", required=True, choices=["qwen", "ministral"])
    b.add_argument("--tokenizer", default=None)
    b.add_argument("--regrade", type=Path, help="needed with --states")
    b.add_argument("--control", type=Path, required=True)
    b.add_argument("--round2", type=Path, help="the stored round's groups files, for which stored rows were baited")
    b.add_argument("--out-dir", type=Path, required=True)
    b.add_argument("--rewards", choices=["recomputed", "stored"], default="recomputed")
    b.add_argument("--min-finals", type=int, default=MIN_FINALS)
    b.add_argument("--seed", type=int, default=SEED)
    b.add_argument("--weights", choices=sorted(WEIGHTS), default="big2x")
    b.add_argument("--accumulation", type=int, default=32, help="completion rows per optimizer step, for the step count")
    args = ap.parse_args(argv)
    return cmd_regrade(args) if args.cmd == "regrade" else cmd_build(args)


if __name__ == "__main__":
    raise SystemExit(main())
