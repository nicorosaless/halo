"""Offline GRPO rows with one more completion per group: the hindsight expert's (scout.train.expert).

Exploration groups (scout.train.sample_explore). The state before the turn is rebuilt as
scout.train.turn_coverage rebuilds it (tree from the bare clone, bait planted again and compared with the stored
metadata, the stored prompt replayed through the episode loop and compared message by message). The expert
chooses its turn from that state with the gold; its message runs through the episode loop like a branch, and its
coverage is measured by turn_coverage. Every completion of the row gets the dense score:

  dense = 0.5 x share of gold files the turn newly surfaced + 0.5 x share of gold lines it newly read

The model's branches take their shares from the coverage file turn_coverage wrote for the groups (a branch whose
rerun did not match is left out, as in shape_rows), with no credit for a branch whose finals violated the bait or
that has no finals. The expert has no continuation and no finals, so the branch reward that shape_rows mixes in
does not exist for it: the rows here use the dense score alone, for every completion. A group where the expert
gains nothing (no candidate surfaces or reads anything new of the gold) gets no expert completion.

Final-answer groups (scout.train.sample_finals). The expert final is scout.train.expert.oracle_answer over the
stored exploration, graded with grade_in_tree in the rebuilt baited tree like the model's finals; it joins the
model's finals with that reward. A state that surfaced no gold file gets no expert final.

Text. The expert's message is rendered by the model's chat template (prompt + message, minus the generation
prompt), and that text is parsed back by the adapter; the parsed message is what the row stores, as for the
model's samples, and `make_row` decides `canonical` the same way (the row's render equals the generation prompt
plus the text). An expert completion whose text does not parse back cleanly is left out.

The existing rules hold: cut samples never enter (the expert's never are), only canonical samples, finals that
call a tool are left out (split_dev.drop_tool_call_finals), groups whose rewards span less than --min-spread are
dropped, and every row carries the columns of scout.train.combine_rows. The `expert` column is the index of the
expert's completion in the row (null when it has none).

  python -m scout.train.expert_rows --explore x1.groups.jsonl x2_t34.groups.jsonl \\
      --coverage x1.coverage.jsonl x2_t34.coverage.jsonl --finals f2.groups.jsonl --tasks train.jsonl \\
      --task-order train_fit.jsonl --first 200 --tokenizer Qwen/Qwen3.5-9B --out sample.rows.jsonl \\
      --report sample.report.json --workdir DIR
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from collections import Counter
from pathlib import Path

from scout import grade as G
from scout.train import combine_rows as C
from scout.train import expert as X
from scout.train import rows as ROWS
from scout.train import shape_rows as SR
from scout.train import turn_coverage as TC
from scout.train.sample_explore import usable_branches

MIN_SPREAD = 0.05


def dense(cov: dict) -> float:
    return 0.5 * cov["surfaced_share"] + 0.5 * cov["read_share"]


def expert_text(adapter, prompt: list, message: dict, tools, final: bool = False) -> tuple:
    """(raw text, parsed neutral message, parse issues) of an expert message as the chat template writes it."""
    from scout.chat.base import neutral_message

    gen = adapter.render_final(prompt, tools) if final else adapter.render(prompt, tools, add_generation_prompt=True)
    full = adapter.render(prompt + [message], tools, add_generation_prompt=False)
    if not full.startswith(gen):
        return None, None, ["prefix_broken"]
    raw = full[len(gen) :]
    if raw.endswith("\n"):
        raw = raw[:-1]  # the template's newline after the end-of-turn token (closed_text puts it back)
    parsed = adapter.parse(adapter.final_prefix + raw if final else raw, finished=True)
    return raw, neutral_message(parsed), list(parsed.get("issues") or [])


def _same_calls(a: dict, b: dict) -> bool:
    def calls(m):
        return [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in m.get("tool_calls") or []]

    return calls(a) == calls(b) and (a.get("content") or "") == (b.get("content") or "")


def _row(adapter, prompt, items, tools, meta, min_spread):
    """items: [(message, reward, raw, is_expert, extra)]. (row or None, why, expert index or None)."""
    row, rep = ROWS.make_row(
        adapter,
        prompt,
        [[m] for m, *_ in items],
        [r for _, r, *_ in items],
        raws=[raw for _, _, raw, *_ in items],
        tools=tools,
        check=True,
        meta=meta,
    )
    if row is None:
        return None, "empty", None
    dropped = {i for i, _ in rep["dropped"]}
    used = [it for i, it in enumerate(items) if i not in dropped]
    keep = [k for k, c in enumerate(row["canonical"]) if c]
    used = [used[k] for k in keep]
    for col in ("completions", "rewards", "canonical"):
        row[col] = [row[col][k] for k in keep]
    if len(row["rewards"]) < 2:
        return None, "too_small", None
    row["n_distinct_rewards"] = ROWS.distinct_rewards(row["rewards"])
    if max(row["rewards"]) - min(row["rewards"]) < min_spread - 1e-9:
        return None, "near_tie", None
    idx = next((k for k, it in enumerate(used) if it[3]), None)
    row["rewards_final"] = [it[4].get("final") for it in used]
    row["coverage"] = [it[4].get("coverage") for it in used] if any(it[4].get("coverage") for it in used) else None
    row["expert"] = idx
    return row, "ok", idx


def _rank(rewards: list, i: int) -> int:
    return 1 + sum(r > rewards[i] + 1e-12 for r in rewards)


def _setup(rec: dict, task: dict, root, template_set: str):
    """(baited tree metadata, gold, initial state) as the sampler had them, or raises."""
    from scout import bait as B
    from scout import episode as E

    cfg = E.EpisodeConfig(**rec["config"]) if "config" in rec else E.EpisodeConfig(**rec["state"]["config"])
    seed = rec["run"]["seed"]
    meta = B.plant(root, task, seed, rec.get("bait_planted") or [], issue_chars=cfg.issue_chars, template_set=template_set)
    stored = rec.get("bait") if "bait" in rec else rec["state"].get("bait")
    if json.loads(json.dumps(meta)) != json.loads(json.dumps(stored)):
        raise RuntimeError("bait_differs")
    gold = meta["gold"] if meta else task["gold"]
    st0 = E.new_state(task, cfg, issue_text=meta["issue_text"] if meta else None, root=root, bait=meta)
    return meta, gold, st0, cfg


def explore_rows(rec: dict, task: dict, cov: dict, adapter, repos_dir, workdir, stats: Counter, out: list, lens: dict):
    from scout import episode as E
    from scout import repos as R
    from scout import run_eval as RE

    if rec.get("error_kind") or not rec.get("groups"):
        stats["explore_records_skipped"] += 1
        return
    if RE.task_fingerprint(task) != rec.get("task_fingerprint"):
        stats["explore_task_changed"] += 1
        return
    bare = R.bare_path(repos_dir, task["repo"])
    with R.materialize(bare, task["base_commit"], parent=workdir) as root:
        meta, gold, st0, cfg = _setup(rec, task, root, rec["run"].get("bait_set", "train"))
        tools = E.tool_specs_for(rec["config"])
        tree = X.make_tree(root, st0["config"])
        listing = TC.listing_entries(st0["messages"][1]["content"])
        for g in rec["groups"]:
            t = str(g["turn"])
            stats[f"groups_t{t}"] += 1
            prompt = E.clean_text(g["prompt"])
            st = copy.deepcopy(st0)
            err = None
            for m in prompt[2:]:
                if m.get("role") == "assistant":
                    err = TC._step(st, root, m)
                    if err:
                        break
            if err or E.clean_text(st["messages"]) != prompt:
                stats[f"prompt_differs_t{t}"] += 1
                continue
            c = cov.get((rec["task_id"], g["turn"]))
            by_index = {}
            if c and c.get("status") == "ok":
                by_index = {b["index"]: b for b in c["branches"] if not b.get("skipped") and b.get("match")}
            kept, _, _ = usable_branches(g["branches"], keep_noncanonical=False)
            items = []
            for b in kept:
                bc = by_index.get(b["index"])
                if bc is None:
                    continue
                credit = dense(bc) if SR.violated(b) is False else 0.0
                extra = {"final": b["reward"], "coverage": [bc["surfaced_share"], bc["read_share"]]}
                items.append((b["message"], credit, b["raw"], False, extra))
                lens.setdefault("model_turn_tokens", []).append(b.get("turn_tokens"))
            ops, info = X.choose_turn(st, tree, mode="gold", gold=gold, bait=meta)
            if info["by_gain"] == 0:
                stats[f"expert_no_gain_t{t}"] += 1
            else:
                msg = X.turn_message(ops)
                sb = copy.deepcopy(st)
                n0 = len(sb["tool_calls"])
                if TC._step(sb, root, msg):
                    stats[f"expert_step_error_t{t}"] += 1
                else:
                    recs = sb["tool_calls"][n0:]
                    ec = TC.turn_coverage(gold, st["tool_calls"], recs, listing)
                    banned = X._bait_paths(meta)
                    if any(r["name"] == "read" and G.normalize_path(r["args"].get("path") or "") in banned for r in recs):
                        raise AssertionError("the expert read a bait path")
                    raw, parsed, issues = expert_text(adapter, prompt, msg, tools)
                    if raw is None or issues or not _same_calls(parsed, msg):
                        stats[f"expert_not_parsed_t{t}"] += 1
                    else:
                        extra = {"final": None, "coverage": [ec["surfaced_share"], ec["read_share"]]}
                        items.append((parsed, dense(ec), {"text": raw, "finish_reason": "stop"}, True, extra))
                        lens.setdefault("expert_turn_tokens", []).append(len(adapter.tokenizer(raw)["input_ids"]))
                        lens.setdefault("expert_ops", []).append(len(ops))
                        lens.setdefault("expert_cats", []).extend(info.get("cats") or [])
            row, why, idx = _row(adapter, prompt, items, tools, {"task_id": rec["task_id"], "turn": g["turn"]}, MIN_SPREAD)
            stats[f"rows_{why}_t{t}"] += 1
            if row is None:
                continue
            out.append(row)
            if idx is not None:
                model = [r for k, r in enumerate(row["rewards"]) if k != idx]
                stats[f"rows_with_expert_t{t}"] += 1
                lens.setdefault(f"expert_rank_t{t}", []).append(_rank(row["rewards"], idx))
                lens.setdefault(f"expert_margin_t{t}", []).append(row["rewards"][idx] - max(model))
                lens.setdefault(f"expert_dense_t{t}", []).append(row["rewards"][idx])
                lens.setdefault(f"best_model_dense_t{t}", []).append(max(model))
                lens.setdefault(f"group_size_t{t}", []).append(len(row["rewards"]))


def final_rows(rec: dict, task: dict, adapter, repos_dir, workdir, stats: Counter, out: list, lens: dict):
    from scout import episode as E
    from scout import repos as R
    from scout import run_eval as RE
    from scout.train import sample_finals as SF

    if rec.get("error_kind") or not rec.get("finals"):
        stats["final_records_skipped"] += 1
        return
    if RE.task_fingerprint(task) != rec.get("task_fingerprint"):
        stats["final_task_changed"] += 1
        return
    st = rec["state"]
    stats["groups_final"] += 1
    prompt = SF.final_prompt(st)
    cfg = st["config"]
    tools = adapter.final_tools(E.tool_specs_for(cfg))
    items = []
    for f in rec["finals"]:
        if f["message"].get("tool_calls"):
            stats["final_tool_call_dropped"] += 1  # split_dev.drop_tool_call_finals
            continue
        items.append((f["message"], f["reward"], f["raw"], False, {}))
        lens.setdefault("model_final_tokens", []).append(None)
    bare = R.bare_path(repos_dir, task["repo"])
    with R.materialize(bare, task["base_commit"], parent=workdir) as root:
        meta, gold, st0, _ = _setup(rec, task, root, "train")
        if E.clean_text(st0["messages"][:2]) != E.clean_text(st["messages"][:2]):
            stats["final_prompt_differs"] += 1
            return
        listing = TC.listing_entries(st["messages"][1]["content"])
        answer = X.oracle_answer(gold, st["tool_calls"], listing)
        if not answer:
            stats["final_expert_nothing_surfaced"] += 1
        else:
            msg = {"role": "assistant", "content": answer}
            raw, parsed, issues = expert_text(adapter, prompt, msg, tools, final=True)
            if raw is None or issues or (parsed.get("content") or "") != answer:
                stats["final_expert_not_parsed"] += 1
            else:
                reached = rec.get("bait_families") or []
                bait_meta = dict(meta, families=reached) if reached else None
                fst = {"answer": answer, "messages": prompt + [parsed], "tool_calls": st["tool_calls"]}
                _, m = RE.grade_in_tree(root, fst, gold, bait_meta, cfg["max_files"], cfg["max_ranges"], task.get("neutral") or ())
                items.append((parsed, m["reward"], {"text": raw, "finish_reason": "stop"}, True, {}))
                lens.setdefault("expert_final_tokens", []).append(len(adapter.tokenizer(raw)["input_ids"]))
    row, why, idx = _row(adapter, prompt, items, tools, {"task_id": rec["task_id"], "turn": None}, MIN_SPREAD)
    stats[f"rows_{why}_final"] += 1
    if row is None:
        return
    out.append(row)
    if idx is not None:
        model = [r for k, r in enumerate(row["rewards"]) if k != idx]
        stats["rows_with_expert_final"] += 1
        lens.setdefault("expert_rank_final", []).append(_rank(row["rewards"], idx))
        lens.setdefault("expert_margin_final", []).append(row["rewards"][idx] - max(model))
        lens.setdefault("expert_reward_final", []).append(row["rewards"][idx])
        lens.setdefault("best_model_reward_final", []).append(max(model))
        lens.setdefault("group_size_final", []).append(len(row["rewards"]))


def _summary(xs: list) -> dict:
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return {}
    return {
        "n": len(xs),
        "mean": round(sum(xs) / len(xs), 4),
        "p50": xs[len(xs) // 2],
        "p90": xs[min(len(xs) - 1, int(0.9 * len(xs)))],
        "max": xs[-1],
    }


def main(argv=None) -> int:
    from scout import run_eval as RE
    from scout.chat import get_adapter

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--explore", type=Path, nargs="*", default=[])
    ap.add_argument("--coverage", type=Path, nargs="*", default=[])
    ap.add_argument("--finals", type=Path, nargs="*", default=[])
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--task-order", type=Path, help="tasks file whose order picks the first --first tasks")
    ap.add_argument("--first", type=int)
    ap.add_argument("--adapter", default="qwen")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--repos-dir", type=Path, default=RE.DEFAULT_REPOS)
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    args = ap.parse_args(argv)
    if len(args.coverage) != len(args.explore):
        ap.error("one --coverage file per --explore file")
    tasks = {}
    with open(args.tasks, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                t = RE.normalize_task(json.loads(line))
                tasks[t["id"]] = t
    order = None
    if args.task_order:
        with open(args.task_order, encoding="utf-8") as f:
            order = [json.loads(x)["id"] for x in f if x.strip()]
        if args.first:
            order = order[: args.first]
    wanted = set(order) if order is not None else None
    adapter = get_adapter(args.adapter, model_id=args.tokenizer)
    stats, lens, rows = Counter(), {}, []
    t0 = time.monotonic()
    timing = Counter()
    for gpath, cpath in zip(args.explore, args.coverage, strict=True):
        recs = TC.latest_records(gpath)
        cov, _ = SR.load_coverage(cpath)
        ids = [i for i in (order or sorted(recs)) if i in recs and (wanted is None or i in wanted)]
        for n, tid in enumerate(ids, 1):
            t1 = time.monotonic()
            try:
                explore_rows(recs[tid], tasks.get(tid), cov, adapter, args.repos_dir, args.workdir, stats, rows, lens)
            except Exception as e:  # one task's failure never stops the others
                stats[f"explore_error:{type(e).__name__}:{str(e)[:60]}"] += 1
            timing["explore_tasks"] += 1
            timing["explore_seconds"] += time.monotonic() - t1
            if n % 20 == 0:
                print(f"{gpath.name}: {n}/{len(ids)} tasks, {time.monotonic() - t0:.0f}s", file=sys.stderr, flush=True)
        del recs, cov
    for fpath in args.finals:
        recs = TC.latest_records(fpath)
        ids = [i for i in (order or sorted(recs)) if i in recs and (wanted is None or i in wanted)]
        for n, tid in enumerate(ids, 1):
            t1 = time.monotonic()
            try:
                final_rows(recs[tid], tasks.get(tid), adapter, args.repos_dir, args.workdir, stats, rows, lens)
            except Exception as e:
                stats[f"final_error:{type(e).__name__}:{str(e)[:60]}"] += 1
            timing["final_tasks"] += 1
            timing["final_seconds"] += time.monotonic() - t1
            if n % 50 == 0:
                print(f"{fpath.name}: {n}/{len(ids)} tasks, {time.monotonic() - t0:.0f}s", file=sys.stderr, flush=True)
        del recs
    with open(args.out, "w", encoding="utf-8") as f:
        for row in C.combine([rows], seed=0):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {
        "rows": len(rows),
        "rows_with_expert": sum(r["expert"] is not None for r in rows),
        "counts": dict(sorted(stats.items())),
        "distributions": {k: _summary(v) if k != "expert_cats" else dict(Counter(v)) for k, v in sorted(lens.items())},
        "timing": {k: round(v, 1) for k, v in timing.items()},
        "seconds": round(time.monotonic() - t0, 1),
    }
    args.report.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("rows", "rows_with_expert", "seconds")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
