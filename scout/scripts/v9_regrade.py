"""Regrade the v9 rollouts on the devbox: every stored reward recomputed in a tree rebuilt from the bare clones.

For each stage A record (and its stage B record): the task's tree at the base commit, the bait planted again with
the record's mode and checked equal to the stored one; every final (base and adapter) graded again as
sample_finals grades it (v8_rows.grade_one); every alternative-turn group rebuilt (the conversation before the turn
replayed step by step from the stored messages, then each stored reply run once) and its touch flags, coverage and
score recomputed (scout.train.v9_alts), with each operation's output size compared with the stored one.

  python scout/scripts/v9_regrade.py --a DIRS --b DIRS --tasks train.jsonl --out regrade.json [--limit N] [--workers 4]
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "scout" / "__init__.py").is_file())))

TOL = 1e-6


def regrade(job) -> dict:
    from scout import bait as B
    from scout import episode as E
    from scout import run_eval as RE
    from scout import trees as TR
    from scout.train import sample_finals as SF
    from scout.train import turn_coverage as TC
    from scout.train import v8_rows as V8
    from scout.train import v9_alts as V9

    rec, brec, task, repos_dir, workdir = job
    out = Counter()
    bad = []
    if task is None or RE.task_fingerprint(task) != rec.get("task_fingerprint"):
        return {"counts": {"task_changed": 1}, "bad": []}
    st = rec["state"]
    meta_s = st.get("bait")
    seed = int(rec["seed"])
    cfg = E.EpisodeConfig(seed=seed, **{k: v for k, v in st["config"].items() if k in E.EpisodeConfig.__dataclass_fields__ and k != "seed"})
    with TR.GitTrees(repos_dir, fetch=False).materialize(task, parent=workdir) as root:
        meta = B.plant(root, task, seed, rec.get("bait_planted") or [], issue_chars=cfg.issue_chars,
                       template_set="train", **V9.plant_kwargs(rec.get("mode")))
        if json.loads(json.dumps(meta)) != json.loads(json.dumps(meta_s)):
            return {"counts": {"bait_differs": 1}, "bad": [rec["task_id"]]}
        out["records_ok"] += 1
        gold = meta["gold"] if meta else task["gold"]
        reached = rec.get("bait_families") or []
        bait_meta = dict(meta, families=reached) if reached else None
        prompt = SF.final_prompt(st)
        for who, r in (("base", rec), ("adapter", brec)):
            for f in (r or {}).get("finals") or []:
                new = V8.grade_one(root, st, prompt, f, gold, bait_meta, task)
                out[f"finals_{who}"] += 1
                if abs(new - f["reward"]) > TOL:
                    out[f"finals_{who}_mismatch"] += 1
                    bad.append({"task_id": rec["task_id"], "who": who, "stored": f["reward"], "new": new})
        listing = TC.listing_entries(st["messages"][1]["content"])
        terms = V9.bait_terms(meta, V9.tree_names(root))
        for g in rec.get("alt_groups") or []:
            if g.get("error"):
                continue
            s0 = E.new_state(task, cfg, issue_text=meta["issue_text"] if meta else None, root=root, bait=meta)
            if E.clean_text(s0["messages"]) != E.clean_text(st["messages"][:2]):
                out["groups_first_messages_differ"] += 1
                continue
            err = None
            for m in st["messages"][2 : g["prompt_len"]]:
                if m.get("role") == "assistant":
                    err = TC._step(s0, root, m)
                    if err:
                        break
            if err or E.clean_text(s0["messages"]) != E.clean_text(st["messages"][: g["prompt_len"]]):
                out["groups_prompt_differs"] += 1
                continue
            out["groups_ok"] += 1
            for smp in g["samples"]:
                if "error" in smp:
                    continue
                sb = copy.deepcopy(s0)
                n_calls = len(sb["tool_calls"])
                TC._step(sb, root, smp["message"])
                ops = sb["tool_calls"][n_calls:]
                sizes = [len(o["output"]) if isinstance(o.get("output"), str) else 0 for o in ops]
                cov = TC.turn_coverage(gold, s0["tool_calls"], ops, listing)
                touched = any(V9.touches(o, terms) for o in ops)
                r = V9.turn_reward(cov, touched)
                out["turn_samples"] += 1
                if sizes != [c["output_chars"] for c in smp["calls"]]:
                    out["turn_sizes_mismatch"] += 1
                if touched != smp["touched"] or abs(r - smp["reward"]) > TOL:
                    out["turn_reward_mismatch"] += 1
                    bad.append({"task_id": rec["task_id"], "turn": g["turn"], "index": smp["index"], "stored": smp["reward"], "new": r})
    return {"counts": dict(out), "bad": bad}


def main(argv=None) -> int:
    from scout import run_eval as RE
    from scout.train import v9_rows as V9R

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", nargs="+", required=True)
    ap.add_argument("--b", nargs="*", default=[])
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--repos-dir", type=Path, default=RE.DEFAULT_REPOS)
    ap.add_argument("--workdir")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    tasks = {}
    with open(a.tasks, encoding="utf-8") as f:
        for x in f:
            if x.strip():
                t = RE.normalize_task(json.loads(x))
                tasks[t["id"]] = t
    A, Bm = V9R.load_records(a.a), V9R.load_records(a.b)
    keys = [k for k, r in sorted(A.items()) if not r.get("error_kind") and r.get("state")][: a.limit]
    jobs = [(A[k], Bm.get(k), tasks.get(k[0]), a.repos_dir, a.workdir) for k in keys]
    total, bad = Counter(), []
    if a.workers <= 1:
        results = map(regrade, jobs)
    else:
        ex = ProcessPoolExecutor(a.workers)
        results = ex.map(regrade, jobs, chunksize=4)
    for res in results:
        total.update(res["counts"])
        bad += res["bad"]
    if a.workers > 1:
        ex.shutdown()
    doc = {"records": len(jobs), "counts": dict(sorted(total.items())), "mismatches": bad[:100]}
    a.out.write_text(json.dumps(doc, indent=1))
    print(json.dumps({"records": len(jobs), "counts": doc["counts"]}))
    mism = sum(v for k, v in total.items() if "mismatch" in k or "differ" in k)
    return 1 if mism else 0


if __name__ == "__main__":
    raise SystemExit(main())
