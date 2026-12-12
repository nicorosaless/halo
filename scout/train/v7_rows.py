"""Row files of the v7 pilot: offline GRPO with an extra alternative, SFT on the extra alternative, and the control.

Inputs, per model: the exploration groups (scout.train.sample_explore) with their coverage (turn_coverage) and
merged turns (scout.train.merged_turns), the final-answer groups (sample_finals) with their supported answers
(scout.train.supported_answers), the current c2 rows (the control's recipe), the tasks, and the ids to leave out
(the large-repository slice of scout.train.v7_split, its repositories' other tasks, and the 140 dev tasks).

<prefix>_v7.grpo.rows.jsonl
  One row per group: the model's samples plus the extra alternative when the group has one.
  - Exploration groups: every completion gets the dense score 0.5 x surfaced share + 0.5 x read share of its own
    turn (turn_coverage), 0 for a sample whose final answers violated the bait or that has none (as in
    expert_rows). The merged turn has no continuation and no finals, so the branch reward the c2 rows mix in
    does not exist for it; the dense score alone is used for every completion of these rows.
  - Final groups: the graded reward of each final; the supported answer's is what scout.grade gave it.
  - Samples: not cut, canonical, scored, with a known coverage (exploration), without a tool call (finals).
  - A group is kept when its completions number at least 2 (exploration) or it has at least 3 finals without a
    tool call (the existing rule of split_dev.drop_tool_call_finals), and when its rewards span at least 0.05.
    Revisited near-tie rule: a group whose samples span less than 0.05 is kept when it has an extra alternative
    strictly above every sample and the whole group spans at least 0.05.
  - Columns of scout.train.combine_rows plus `extra` (index of the extra alternative, null without one) and
    `extra_kind` ("merged" or "supported"); uniform, shuffled with --seed.
<prefix>_v7.sft.rows.jsonl
  One row per extra alternative whose score is strictly above the mean of its group's samples: `prompt` is the
  conversation before the turn with the extra alternative as the last assistant message, `tools` as in the GRPO
  rows (the tool declarations as JSON text for exploration turns, null for final answers). Halo's SFT trains the
  last assistant turn only (`train_on_last_assistant_only`).
<prefix>_v7.control.rows.jsonl
  The c2 rows (shaped reward, samples only) minus the left-out tasks and minus exploration rows whose samples all
  have the same coverage.
<name>.weighted.rows.jsonl
  The same rows, with every row of a task from a repository of --big-files files or more, or with several gold
  files, written twice (shuffled again).
pilot/<name>...
  The same files cut to --pilot-tasks training tasks, stratified by language, repository size and one against
  several gold files (seeded).

  python -m scout.train.v7_rows --prefix qwen9b --adapter qwen \\
      --explore round2/qwen9b_x1.groups.jsonl round2/qwen9b_x2_t34.groups.jsonl \\
      --coverage work-coverage/qwen9b_x1.coverage.jsonl work-coverage/qwen9b_x2_t34.coverage.jsonl \\
      --merged v7/qwen9b_x1.merged.jsonl v7/qwen9b_x2_t34.merged.jsonl \\
      --finals round2/qwen9b_f2.groups.jsonl --supported v7/qwen9b_f2.supported.jsonl \\
      --control-source round2/qwen9b_c2.fit.rows.jsonl --tasks train.jsonl --exclude v7/excluded_all.txt \\
      --out-dir v7
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from scout.train import merged_turns as MT
from scout.train import rows as ROWS
from scout.train import shape_rows as SR
from scout.train import supported_answers as SA
from scout.train.combine_rows import COLUMNS as C_COLUMNS

COLUMNS = (*C_COLUMNS, "extra", "extra_kind")
SFT_COLUMNS = ("prompt", "tools", "task_id", "turn", "extra_kind", "after", "reward", "samples_mean", "samples_best")
MIN_SPREAD = 0.05
MIN_FINALS = 3
BIG_FILES = 500
PILOT_TASKS = 500
SEED = 20261208
EPS = 1e-9


def keep_group(sample_rewards: list, extra_reward=None, min_spread: float = MIN_SPREAD) -> bool:
    """The near-tie rule (module doc)."""
    if not sample_rewards:
        return False
    s_spread = max(sample_rewards) - min(sample_rewards)
    if extra_reward is None:
        return s_spread >= min_spread - EPS
    allr = list(sample_rewards) + [extra_reward]
    if max(allr) - min(allr) < min_spread - EPS:
        return False
    return s_spread >= min_spread - EPS or extra_reward > max(sample_rewards) + 1e-12


def make_group_row(adapter, prompt, items, tools, meta) -> tuple:
    """items: [(message, reward, raw, is_extra, extra columns)]. (row or None, why). Completions the template or
    the canonical check drops leave the row; the extra's index is recomputed."""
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
        return None, "empty"
    dropped = {i for i, _ in rep["dropped"]}
    used = [it for i, it in enumerate(items) if i not in dropped]
    keep = [k for k, c in enumerate(row["canonical"]) if c]
    used = [used[k] for k in keep]
    for col in ("completions", "rewards", "canonical"):
        row[col] = [row[col][k] for k in keep]
    row["n_distinct_rewards"] = ROWS.distinct_rewards(row["rewards"])
    idx = next((k for k, it in enumerate(used) if it[3]), None)
    row["extra"] = idx
    row["rewards_final"] = [it[4].get("final") for it in used]
    covs = [it[4].get("coverage") for it in used]
    row["coverage"] = covs if any(c is not None for c in covs) else None
    return row, "ok"


def split_rewards(row: dict) -> tuple:
    idx = row.get("extra")
    samples = [r for k, r in enumerate(row["rewards"]) if k != idx]
    return samples, (row["rewards"][idx] if idx is not None else None)


def _uniform(row: dict, columns=COLUMNS) -> dict:
    return {c: row.get(c) for c in columns}


class Line:
    """A written row kept as its JSON text (rows are held for the shuffle; text takes a fraction of the memory)."""

    __slots__ = ("task_id", "tools_null", "after", "text")

    def __init__(self, row: dict):
        self.task_id = row["task_id"]
        self.tools_null = row.get("tools") is None
        self.after = row.get("after")
        self.text = json.dumps(row, ensure_ascii=False)


def sft_row(adapter, prompt: list, message: dict, tools, meta: dict) -> dict:
    """`after` is the role of the message before the trained one: Ministral's template writes [/INST] after a user
    message and only [/TOOL_RESULTS] after tool output, so its SFT rows split by the marker Halo must find."""
    return _uniform(
        dict(
            meta,
            after=prompt[-1].get("role"),
            prompt=adapter.template_messages(prompt + [message]),
            tools=None if tools is None else json.dumps(tools, ensure_ascii=False),
        ),
        SFT_COLUMNS,
    )


# -- exploration -------------------------------------------------------------------------------------------


def explore_rows(rec, cov, merged, adapter, stats, lens, grpo_out, sft_out, kind_key="merged"):
    from scout import episode as E

    tools = E.tool_specs_for(rec["config"])
    for g in rec.get("groups") or []:
        t = f"t{g['turn']}"
        stats[f"groups_{t}"] += 1
        c = cov.get((rec["task_id"], g["turn"]))
        by_index = {b["index"]: b for b in (c or {}).get("branches") or [] if c.get("status") == "ok" and not b.get("skipped") and b.get("match")}
        samples = MT.usable_samples(g, c)
        items = []
        for b in samples:
            bc = by_index[b["index"]]
            credit = MT.dense(bc) if SR.violated(b) is False else 0.0
            items.append((b["message"], credit, b["raw"], False, {"final": b["reward"], "coverage": [bc["surfaced_share"], bc["read_share"]]}))
        m = merged.get((rec["task_id"], g["turn"]))
        has = m is not None and m.get("status") == "ok"
        stats[f"merged_status_{m.get('status') if m else 'missing'}_{t}"] += 1
        if has:
            items.append((m["message"], m["dense"], m["raw"], True, {"final": None, "coverage": m["coverage"]}))
        prompt = E.clean_text(g["prompt"])
        meta = {"task_id": rec["task_id"], "turn": g["turn"], "extra_kind": kind_key if has else None}
        if not items:
            stats[f"rows_empty_{t}"] += 1
            continue
        row, why = make_group_row(adapter, prompt, items, tools, meta)
        if row is None:
            stats[f"rows_{why}_{t}"] += 1
            continue
        if has and row["extra"] is None:
            stats[f"merged_not_canonical_{t}"] += 1
            row["extra_kind"] = None
        s, x = split_rewards(row)
        if row["extra"] is not None and s:
            _extra_stats(lens, t, s, x, row)
            lens.setdefault(f"merged_ops_{t}", []).append(m["n_ops"])
            lens.setdefault(f"merged_tokens_{t}", []).append(m["tokens"])
            lens.setdefault(f"sample_ops_{t}", []).extend(m.get("sample_ops") or [])
            lens.setdefault(f"sample_tokens_{t}", []).extend(b.get("turn_tokens") for b in samples if (b.get("turn_tokens") or -1) >= 0)
            lens.setdefault(f"pool_over_8_{t}", []).append(int(m["pool"]["pool"] > 8))
            lens.setdefault(f"pool_size_{t}", []).append(m["pool"]["pool"])
            if x > statistics.fmean(s) + 1e-12:
                sft_out.append(
                    Line(sft_row(adapter, prompt, m["message"], tools, dict(meta, reward=x, samples_mean=statistics.fmean(s), samples_best=max(s))))
                )
                stats[f"sft_rows_{t}"] += 1
        if len(row["rewards"]) < 2:
            stats[f"rows_too_small_{t}"] += 1
            continue
        if not keep_group(s, x):
            stats[f"rows_near_tie_{t}"] += 1
            continue
        if x is not None and max(s) - min(s) < MIN_SPREAD - EPS:
            stats[f"rows_kept_by_extra_{t}"] += 1
        stats[f"rows_{t}"] += 1
        stats[f"rows_with_extra_{t}"] += row["extra"] is not None
        grpo_out.append(Line(_uniform(row)))


def _extra_stats(lens, t, s, x, row):
    best = max(s)
    lens.setdefault(f"extra_vs_best_{t}", []).append("strictly_best" if x > best + 1e-12 else "tied" if abs(x - best) <= 1e-12 else "below")
    lens.setdefault(f"extra_minus_best_{t}", []).append(x - best)
    lens.setdefault(f"extra_minus_mean_{t}", []).append(x - statistics.fmean(s))
    lens.setdefault(f"extra_score_{t}", []).append(x)
    lens.setdefault(f"best_sample_{t}", []).append(best)
    lens.setdefault(f"mean_sample_{t}", []).append(statistics.fmean(s))
    lens.setdefault(f"samples_spread_under_005_{t}", []).append(int(best - min(s) < MIN_SPREAD - EPS))


# -- finals ------------------------------------------------------------------------------------------------


def final_rows(rec, sup, adapter, stats, lens, grpo_out, sft_out):
    from scout import episode as E
    from scout.train import sample_finals as SF

    t = "final"
    stats["groups_final"] += 1
    st = rec["state"]
    prompt = SF.final_prompt(st)
    tools = adapter.final_tools(E.tool_specs_for(st["config"]))
    samples = SA.usable_finals(rec["finals"])
    items = [(f["message"], f["reward"], f["raw"], False, {}) for f in samples]
    has = sup is not None and sup.get("status") == "ok"
    stats[f"supported_status_{sup.get('status') if sup else 'missing'}"] += 1
    if has:
        items.append((sup["message"], sup["reward"], sup["raw"], True, {}))
    if not items:
        stats["rows_empty_final"] += 1
        return
    meta = {"task_id": rec["task_id"], "turn": None, "extra_kind": "supported" if has else None}
    row, why = make_group_row(adapter, prompt, items, tools, meta)
    if row is None:
        stats[f"rows_{why}_final"] += 1
        return
    if has and row["extra"] is None:
        stats["supported_not_canonical"] += 1
        row["extra_kind"] = None
    s, x = split_rewards(row)
    if row["extra"] is not None and s:
        _extra_stats(lens, t, s, x, row)
        lens.setdefault("supported_files", []).append(len(sup["cited"]))
        lens.setdefault("supported_gold_files", []).append(sup["n_gold_files"])
        lens.setdefault("sample_files", []).extend(f["n_cited"] for f in samples)
        lens.setdefault("range_width", []).extend(b - a + 1 for _, runs in sup["cited"] for a, b in runs)
        lens.setdefault("ranges_per_file", []).extend(len(runs) for _, runs in sup["cited"])
        lens.setdefault("supported_tokens", []).append(sup["tokens"])
        if x > statistics.fmean(s) + 1e-12:
            sft_out.append(Line(sft_row(adapter, prompt, sup["message"], tools, dict(meta, reward=x, samples_mean=statistics.fmean(s), samples_best=max(s)))))
            stats["sft_rows_final"] += 1
    if len(s) < MIN_FINALS:
        stats["rows_too_small_final"] += 1
        return
    if not keep_group(s, x):
        stats["rows_near_tie_final"] += 1
        return
    if x is not None and max(s) - min(s) < MIN_SPREAD - EPS:
        stats["rows_kept_by_extra_final"] += 1
    stats["rows_final"] += 1
    stats["rows_with_extra_final"] += row["extra"] is not None
    grpo_out.append(Line(_uniform(row)))


# -- control, weights, pilot ---------------------------------------------------------------------------------


def control_rows(path, skip: set, stats) -> list:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            kind = "final" if row.get("turn") is None else f"t{row['turn']}"
            if row["task_id"] in skip:
                stats[f"control_left_out_{kind}"] += 1
                continue
            cov = row.get("coverage")
            if row.get("turn") is not None and cov and len({tuple(c) for c in cov}) == 1:
                stats[f"control_same_coverage_{kind}"] += 1
                continue
            stats[f"control_rows_{kind}"] += 1
            out.append(Line(_uniform(row)))
    return out


def shuffle(rows: list, seed: int) -> list:
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    return rows


def weighted(rows: list, heavy: set, seed: int) -> list:
    return shuffle(rows + [r for r in rows if r.task_id in heavy], seed + 1)


def _bucket_lang(lang: str, common: set) -> str:
    return lang if lang in common else "other"


def pilot_tasks(task_ids: list, info: dict, n: int, seed: int) -> list:
    """`n` tasks stratified by language (the 8 most common, the rest as one), repository size (>= BIG_FILES files
    or not) and one against several gold files; proportional allocation by largest remainder, seeded order
    inside each stratum."""
    ids = sorted(set(task_ids))
    if len(ids) <= n:
        return ids
    common = {lang for lang, _ in Counter(info[i]["language"] for i in ids).most_common(8)}
    strata = defaultdict(list)
    for i in ids:
        t = info[i]
        strata[(_bucket_lang(t["language"], common), t["repo_files"] >= BIG_FILES, t["n_gold"] > 1)].append(i)
    total = len(ids)
    quota = {k: n * len(v) / total for k, v in strata.items()}
    take = {k: int(q) for k, q in quota.items()}
    rest = n - sum(take.values())
    for k in sorted(quota, key=lambda k: (-(quota[k] - take[k]), str(k))):
        if rest <= 0:
            break
        take[k] += 1
        rest -= 1
    out = []
    for k, v in strata.items():
        v = sorted(v, key=lambda i: hashlib.sha256(f"{seed}:{i}".encode()).hexdigest())
        out.extend(v[: take[k]])
    return sorted(out)


def write_jsonl(path: Path, rows: list) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(r.text + "\n")


def first_block_has_every_kind(rows: list, block: int = 200) -> bool:
    kinds = {r.tools_null for r in rows}
    return {r.tools_null for r in rows[:block]} == kinds


def _summary(xs: list) -> dict:
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return {}
    if isinstance(xs[0], str):
        return dict(Counter(xs))
    return {
        "n": len(xs),
        "mean": round(statistics.fmean(xs), 4),
        "p10": xs[int(0.1 * (len(xs) - 1))],
        "p50": xs[len(xs) // 2],
        "p90": xs[int(0.9 * (len(xs) - 1))],
        "max": xs[-1],
    }


def task_info(path) -> dict:
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                t = json.loads(line)
                gold = t["gold"]
                if isinstance(gold, str):
                    import ast

                    gold = ast.literal_eval(gold)
                out[t["id"]] = {
                    "repo": t["repo"],
                    "language": t.get("language") or "unknown",
                    "repo_files": int(t.get("repo_files") or 0),
                    "n_gold": len({g["path"] for g in gold}),
                }
    return out


def load_extras(paths) -> dict:
    out = {}
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if r.get("version") == MT.VERSION or r.get("version") == SA.VERSION:
                        out[(r["task_id"], r.get("turn"))] = r
    return out


def main(argv=None) -> int:
    from scout.chat import get_adapter

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--adapter", required=True, choices=["qwen", "ministral"])
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--explore", type=Path, nargs="+", required=True)
    ap.add_argument("--coverage", type=Path, nargs="+", required=True)
    ap.add_argument("--merged", type=Path, nargs="+", required=True)
    ap.add_argument("--finals", type=Path, required=True)
    ap.add_argument("--supported", type=Path, required=True)
    ap.add_argument("--control-source", type=Path, required=True)
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--exclude", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--pilot-tasks", type=int, default=PILOT_TASKS)
    ap.add_argument("--limit", type=int, help="first N tasks of each groups file (smoke runs)")
    args = ap.parse_args(argv)
    t0 = time.monotonic()
    skip = MT.read_ids(args.exclude)
    info = task_info(args.tasks)
    adapter = get_adapter(args.adapter, model_id=args.tokenizer)
    stats, lens = Counter(), {}
    grpo, sft = [], []
    for gpath, cpath, mpath in zip(args.explore, args.coverage, args.merged, strict=True):
        cov = MT.load_coverage(cpath)
        merged = load_extras([mpath])
        index = MT.index_records(gpath)
        for tid, off in sorted(index.items(), key=lambda kv: kv[1])[: args.limit]:
            if tid in skip:
                stats["explore_records_left_out"] += 1
                continue
            rec = MT.read_at(gpath, off)
            if rec.get("error_kind") or not rec.get("groups"):
                stats["explore_records_skipped"] += 1
                continue
            explore_rows(rec, cov, merged, adapter, stats, lens, grpo, sft)
        print(f"{gpath.name}: {len(grpo)} rows so far, {time.monotonic() - t0:.0f}s", file=sys.stderr, flush=True)
        del cov, merged
    sup = load_extras([args.supported])
    index = MT.index_records(args.finals)
    for tid, off in sorted(index.items(), key=lambda kv: kv[1])[: args.limit]:
        if tid in skip:
            stats["final_records_left_out"] += 1
            continue
        rec = MT.read_at(args.finals, off)
        if rec.get("error_kind") or not rec.get("finals"):
            stats["final_records_skipped"] += 1
            continue
        final_rows(rec, sup.get((tid, None)), adapter, stats, lens, grpo, sft)
    print(f"finals: {len(grpo)} rows, {time.monotonic() - t0:.0f}s", file=sys.stderr, flush=True)
    control = control_rows(args.control_source, skip, stats)

    heavy = {i for i, t in info.items() if t["repo_files"] >= BIG_FILES or t["n_gold"] > 1}
    files = {
        f"{args.prefix}_v7.grpo.rows.jsonl": shuffle(grpo, args.seed),
        f"{args.prefix}_v7.sft.rows.jsonl": shuffle(sft, args.seed),
        f"{args.prefix}_v7.control.rows.jsonl": shuffle(control, args.seed),
    }
    if args.adapter == "ministral":
        # one assistant marker per Halo SFT run: [/INST] after a user message, [/TOOL_RESULTS] after tool output
        sft_rows = files[f"{args.prefix}_v7.sft.rows.jsonl"]
        files[f"{args.prefix}_v7.sft.inst.rows.jsonl"] = [r for r in sft_rows if r.after == "user"]
        files[f"{args.prefix}_v7.sft.tool.rows.jsonl"] = [r for r in sft_rows if r.after == "tool"]
        if len(files[f"{args.prefix}_v7.sft.inst.rows.jsonl"]) + len(files[f"{args.prefix}_v7.sft.tool.rows.jsonl"]) != len(sft_rows):
            raise SystemExit("an SFT row follows neither a user nor a tool message")
    for name in list(files):
        files[name.replace(".rows.jsonl", ".weighted.rows.jsonl")] = weighted(files[name], heavy, args.seed)
    train_ids = sorted({r.task_id for r in files[f"{args.prefix}_v7.grpo.rows.jsonl"]})
    pilot = set(pilot_tasks(train_ids, info, args.pilot_tasks, args.seed))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "pilot").mkdir(exist_ok=True)
    (args.out_dir / "pilot" / f"{args.prefix}_pilot_task_ids.txt").write_text("".join(i + "\n" for i in sorted(pilot)))
    written = {}
    for name, rows in files.items():
        if not first_block_has_every_kind(rows):
            raise SystemExit(f"{name}: the first 200 rows miss a kind of row; try another --seed")
        write_jsonl(args.out_dir / name, rows)
        cut = [r for r in rows if r.task_id in pilot]
        write_jsonl(args.out_dir / "pilot" / name.replace("_v7.", "_v7.pilot."), cut)
        written[name] = {"rows": len(rows), "pilot_rows": len(cut), "tasks": len({r.task_id for r in rows})}
    pilot_info = [info[i] for i in pilot]
    report = {
        "prefix": args.prefix,
        "files": written,
        "counts": dict(sorted(stats.items())),
        "distributions": {k: _summary(v) for k, v in sorted(lens.items())},
        "pilot": {
            "tasks": len(pilot),
            "big_repo_share": round(sum(t["repo_files"] >= BIG_FILES for t in pilot_info) / max(1, len(pilot_info)), 3),
            "several_gold_share": round(sum(t["n_gold"] > 1 for t in pilot_info) / max(1, len(pilot_info)), 3),
            "languages": dict(Counter(t["language"] for t in pilot_info).most_common()),
        },
        "train_tasks": {
            "tasks": len(train_ids),
            "big_repo_share": round(sum(info[i]["repo_files"] >= BIG_FILES for i in train_ids) / max(1, len(train_ids)), 3),
            "several_gold_share": round(sum(info[i]["n_gold"] > 1 for i in train_ids) / max(1, len(train_ids)), 3),
        },
        "seed": args.seed,
        "seconds": round(time.monotonic() - t0, 1),
    }
    (args.out_dir / f"{args.prefix}_v7.report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({"files": written, "seconds": report["seconds"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
