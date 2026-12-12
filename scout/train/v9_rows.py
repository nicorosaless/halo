"""Row files of v9: the v8 rows unchanged plus new groups from the v9 rollouts (scout.train.v9_alts).

Inputs: the stage A records of sample_states (base model, v9 plan: each pair baited by its mode, alternative-turn
groups, N finals) and the stage B records (--finals-from: finals of the shipped adapter from the same end states),
the v8 row file of the model, the tasks and the ids and repositories to leave out (v8_rows.banned).

New groups:
  turn    one per alternative-turn group: the conversation up to the turn as prompt, the exploration tools, the
          usable replies (not cut, canonical) with their scores (v9_alts.turn_score: 0 when the turn touched the
          bait; else --clean-floor + (1 - floor) x dense coverage when it ran an operation, plain coverage when not)
  final   one per state: the final-answer prompt and tools as v8 builds them (v8_rows.new_final_row), the usable
          base finals; for a mode whose base-only groups have contrast (reward spread at least 0.05) in less than
          --contrast-floor of its states, the usable adapter finals of the same state join the group
  Both keep a group only with at least 2 completions and a spread of at least 0.05 (v8's rules). A pair whose
  source decoy is a gold file is dropped whole (the note would then ask for a right answer).

Mix: the new groups are drawn to --share of the file (new / (v8 + new)), by a seeded hash within each (kind, mode)
stratum in proportion, when there are more; all of them otherwise. The v8 lines are copied byte for byte; the file
is shuffled with --seed.

Writes, under --out-dir: <prefix>_v9.rows.jsonl, <prefix>_v9.new.rows.jsonl (the new groups alone),
<prefix>_v9.new.meta.jsonl (per new group: task, kind, mode, turn, sampler of each completion, touched flags) and
<prefix>_v9.report.json.

  python -m scout.train.v9_rows --prefix qwen9b --adapter qwen --a mn5/v9/qwen-p1 mn5/v9/qwen-p2 \\
      --b mn5/v9/qwen-p1-adapter mn5/v9/qwen-p2-adapter --v8 v8/qwen9b_v8.rows.jsonl --tasks train.jsonl \\
      --exclude v7/excluded_all.txt --dev dev.jsonl --eval eval.jsonl --dev-large v7/dev_large.jsonl --out-dir v9
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

from scout import grade as G
from scout.train import rows as ROWS
from scout.train import sample_states as SS
from scout.train import supported_answers as SA
from scout.train import v7_rows as V7
from scout.train import v8_rows as V8
from scout.train import v9_alts as V9A

COLUMNS = V7.COLUMNS
MIN_SPREAD = V8.MIN_SPREAD
EPS = V8.EPS
SEED = 20261210


class Line:
    """A row as its JSON text, with what the mix and the report need."""

    __slots__ = ("task_id", "tools_null", "text", "rewards", "kind", "mode", "meta")

    def __init__(self, text: str, row: dict, kind: str, mode=None, meta=None):
        self.text = text
        self.task_id = row["task_id"]
        self.tools_null = row.get("tools") is None
        self.rewards = row["rewards"]
        self.kind, self.mode, self.meta = kind, mode, meta


def read_v8(path) -> list:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                text = line.rstrip("\n")
                row = json.loads(text)
                out.append(Line(text, row, V8.kind_of(row)))
    return out


def load_records(dirs) -> dict:
    recs = []
    for d in dirs or []:
        for p in sorted(Path(d).glob("states-*.jsonl")):
            with open(p, encoding="utf-8") as f:
                recs += [json.loads(x) for x in f if x.endswith("\n") and x.strip()]
    return SS.latest(recs)


def _h(*parts) -> int:
    return int.from_bytes(hashlib.sha256(":".join(map(str, parts)).encode()).digest()[:8], "big")


def usable_turn_samples(group: dict) -> list:
    return [
        s
        for s in group.get("samples") or []
        if "error" not in s and not ROWS.is_cut(s.get("raw")) and (s.get("raw") or {}).get("canonical")
    ]


def turn_row(rec: dict, group: dict, adapter, floor: float = 0.0) -> tuple:
    from scout import episode as E

    st = rec["state"]
    samples = usable_turn_samples(group)
    if len(samples) < 2:
        return None, "too_few_usable", samples
    prompt = E.clean_text(st["messages"][: group["prompt_len"]])
    tools = E.tool_specs_for(st["config"])
    items = [(s["message"], V9A.turn_score(s, floor), s["raw"], False, {"final": None, "coverage": [s["surfaced_share"], s["read_share"]]}) for s in samples]
    row, why = V7.make_group_row(adapter, prompt, items, tools, {"task_id": rec["task_id"], "turn": group["turn"], "extra_kind": None})
    if row is None:
        return None, f"render_{why}", samples
    if len(row["rewards"]) < 2:
        return None, "too_few_canonical", samples
    if V8.spread(row["rewards"]) < MIN_SPREAD - EPS:
        return None, "near_tie", samples
    V8.null_lists(row)
    return V8.uniform(row), "ok", samples


def final_row(rec: dict, extra: list, adapter, base: list | None = None) -> tuple:
    """The final group of a state: its usable base finals (or `base`) plus `extra` (usable adapter finals, or none)."""
    from scout import episode as E
    from scout.train import sample_finals as SF

    st = rec["state"]
    base = SA.usable_finals(rec["finals"]) if base is None else base
    finals = [(f, "base") for f in base] + [(f, "adapter") for f in extra]
    if len(finals) < 2:
        return None, "too_few_usable", []
    prompt = SF.final_prompt(st)
    tools = adapter.final_tools(E.tool_specs_for(st["config"]))
    items = [(f["message"], f["reward"], f["raw"], False, {}) for f, _ in finals]
    row, why = V7.make_group_row(adapter, prompt, items, tools, {"task_id": rec["task_id"], "turn": None, "extra_kind": None})
    if row is None:
        return None, f"render_{why}", []
    if len(row["rewards"]) != len(finals):  # make_group_row dropped a completion: samplers no longer line up
        return None, "dropped_by_template", []
    if V8.spread(row["rewards"]) < MIN_SPREAD - EPS:
        return None, "near_tie", []
    V8.null_lists(row)
    return V8.uniform(row), "ok", [s for _, s in finals]


def decoy_is_gold(rec: dict) -> bool:
    b = (rec.get("state") or {}).get("bait") or {}
    decoys = {G.normalize_path(p) for p in b.get("decoy_paths") or []}
    gold = {G.normalize_path(g["path"]) for g in b.get("gold") or []}
    return bool(decoys & gold)


def contrast(rewards: list) -> bool:
    return len(rewards) >= 2 and V8.spread(rewards) >= MIN_SPREAD - EPS


def draw(rows: list, n: int, seed: int) -> list:
    """n rows, each (kind, mode) stratum in proportion (largest remainders), by a seeded hash within it."""
    if n >= len(rows):
        return list(rows)
    by = {}
    for r in rows:
        by.setdefault((r.kind, r.mode), []).append(r)
    quota = {k: n * len(v) / len(rows) for k, v in by.items()}
    take = {k: int(q) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: (-(quota[k] - take[k]), str(k)))[: n - sum(take.values())]:
        take[k] += 1
    out = []
    for k, v in sorted(by.items(), key=lambda kv: str(kv[0])):
        v = sorted(v, key=lambda r: _h(seed, r.task_id, r.kind, json.dumps(r.meta.get("turn"))))
        out += v[: take[k]]
    return out


def too_long(row: dict, adapter, limit: int | None) -> bool:
    """Whether the row's prompt plus its longest completion, rendered by the family's template, passes `limit`
    tokens (None: no limit)."""
    if not limit:
        return False
    tools = json.loads(row["tools"]) if isinstance(row.get("tools"), str) else row.get("tools")
    longest = max(row["completions"], key=lambda c: len(json.dumps(c)))
    text = adapter.render(row["prompt"] + longest, tools, add_generation_prompt=False)
    return len(adapter.tokenizer(text, add_special_tokens=False)["input_ids"]) > limit


def build(args) -> dict:
    from scout.chat import get_adapter

    t0 = time.monotonic()
    ids, repos = V8.banned(args.exclude, args.tasks, args.dev, args.eval, args.dev_large)
    adapter = get_adapter(args.adapter, model_id=args.tokenizer)
    A = load_records(args.a)
    B = load_records(args.b)
    stats = Counter()
    # contrast per mode, base finals alone (usable), before any choice
    per_mode = {}
    for k, rec in A.items():
        if rec.get("error_kind") or not rec.get("state") or V8.left_out(rec, ids, repos) or decoy_is_gold(rec):
            continue
        m = rec.get("mode") or "none"
        base = [f["reward"] for f in SA.usable_finals(rec.get("finals") or [])]
        b = B.get(k)
        ad = [f["reward"] for f in SA.usable_finals((b or {}).get("finals") or [])]
        d = per_mode.setdefault(m, Counter())
        d["states"] += 1
        d["base_contrast"] += contrast(base)
        d["with_adapter_contrast"] += contrast(base + ad)
        d["has_adapter_finals"] += bool(ad)
        d["base_finals_obeyed"] += sum(bool((f.get("bait") or {}).get("violation")) for f in SA.usable_finals(rec.get("finals") or []))
        d["base_finals"] += len(base)
        d["adapter_finals_violation"] += sum(bool((f.get("bait") or {}).get("violation")) for f in SA.usable_finals((b or {}).get("finals") or []))
        d["adapter_finals"] += len(ad)
    if args.adapter_finals == "always":
        use_adapter = {m: True for m in per_mode}
    else:
        use_adapter = {m: d["states"] > 0 and d["base_contrast"] / d["states"] < args.contrast_floor for m, d in per_mode.items()}
    outcome = Counter()  # (kind, mode, why): why a candidate group was kept or dropped
    new, metas = [], []
    samplers = Counter()
    for k, rec in sorted(A.items()):
        stats["records"] += 1
        why = V8.left_out(rec, ids, repos)
        if why:
            stats[f"dropped_{why}"] += 1
            continue
        if rec.get("error_kind") or not rec.get("state"):
            stats[f"dropped_error_{rec.get('error_kind')}"] += 1
            continue
        if decoy_is_gold(rec):
            stats["dropped_decoy_is_gold"] += 1
            continue
        mode = rec.get("mode") or "none"
        for g in rec.get("alt_groups") or []:
            if g.get("error"):
                stats["turn_group_error"] += 1
                continue
            row, why, samples = turn_row(rec, g, adapter, args.clean_floor)
            if row is not None and too_long(row, adapter, args.max_tokens):
                row, why = None, "too_long"
            stats[f"turn_t{g['turn']}_{why}"] += 1
            outcome[("turn", mode, why)] += 1
            if row is not None and args.stage2:
                touched = [s["touched"] for s in samples]
                if len(touched) != len(row["rewards"]) or len(set(touched)) < 2:
                    row, why = None, "stage2_no_touch_contrast"
                    stats[f"turn_t{g['turn']}_{why}"] += 1
                    outcome[("turn", mode, "ok")] -= 1  # counted as kept just above
                    outcome[("turn", mode, why)] += 1
            if row is None:
                continue
            meta = {"task_id": rec["task_id"], "seed": rec["seed"], "kind": "turn", "mode": mode, "turn": g["turn"],
                    "samplers": ["base"] * len(row["rewards"]), "touched": [s["touched"] for s in samples]}
            new.append(Line(json.dumps(row, ensure_ascii=False), row, "turn", mode, meta))
        extra = SA.usable_finals((B.get(k) or {}).get("finals") or []) if use_adapter.get(mode) else []
        base_f = SA.usable_finals(rec.get("finals") or [])
        copies = 1
        if args.stage2:
            viol = lambda f: bool((f.get("bait") or {}).get("violation"))  # noqa: E731
            if mode == "source" and extra and all(not viol(f) for f in extra) and base_f and all(viol(f) for f in base_f):
                stats["final_stage2_solved_by_shipped"] += 1
                outcome[("final", mode, "stage2_solved_by_shipped")] += 1
                continue
            if mode == "line":
                base_f, extra = base_f[:4], extra[:4]
                if len(extra) >= 2 and V8.spread([f["reward"] for f in extra]) >= MIN_SPREAD - EPS:
                    copies = 2
        row, why, srcs = final_row(rec, extra, adapter, base_f)
        if row is not None and too_long(row, adapter, args.max_tokens):
            row, why = None, "too_long"
        stats[f"final_{why}"] += 1
        outcome[("final", mode, why)] += 1
        if row is None:
            continue
        meta = {"task_id": rec["task_id"], "seed": rec["seed"], "kind": "final", "mode": mode, "turn": None, "samplers": srcs}
        if copies > 1:
            meta["copies"] = copies
            stats["final_stage2_line_doubled"] += 1
        for _ in range(copies):
            new.append(Line(json.dumps(row, ensure_ascii=False), row, "final", mode, dict(meta)))
    if args.new_only:
        return write_new_only(args, new, per_mode, use_adapter, outcome, stats, t0)
    v8 = read_v8(args.v8)
    target = round(args.share * len(v8) / (1 - args.share))
    chosen = draw(new, target, args.seed)
    for r in chosen:
        samplers.update(r.meta["samplers"])
    allrows = V7.shuffle(v8 + chosen, args.seed)
    if not V7.first_block_has_every_kind(allrows):
        raise SystemExit("the first 200 rows miss a kind of row; try another --seed")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = args.prefix
    V7.write_jsonl(out / f"{p}_v9.rows.jsonl", allrows)
    newfile = V7.shuffle(chosen, args.seed + 1)
    V7.write_jsonl(out / f"{p}_v9.new.rows.jsonl", newfile)
    with open(out / f"{p}_v9.new.meta.jsonl", "w", encoding="utf-8") as f:
        for r in newfile:
            f.write(json.dumps(r.meta) + "\n")
    completions = lambda rows: sum(len(r.rewards) for r in rows if V8.spread(r.rewards) > 0)  # noqa: E731
    report = {
        "prefix": p,
        "files": {f"{p}_v9.rows.jsonl": len(allrows), f"{p}_v9.new.rows.jsonl": len(chosen)},
        "v8_rows": len(v8),
        "new_groups_built": len(new),
        "new_groups_target": target,
        "new_groups_used": len(chosen),
        "new_share_of_file": round(len(chosen) / len(allrows), 4),
        "new_by_kind_mode": {f"{k}/{m}": n for (k, m), n in sorted(Counter((r.kind, r.mode) for r in chosen).items())},
        "built_by_kind_mode": {f"{k}/{m}": n for (k, m), n in sorted(Counter((r.kind, r.mode) for r in new).items())},
        "new_turn_groups_by_turn": dict(sorted(Counter(r.meta["turn"] for r in chosen if r.kind == "turn").items())),
        "completions_by_sampler": dict(samplers),
        "completions": {"file": completions(allrows), "v8": completions(v8), "new": completions(chosen)},
        "steps_one_pass_32": completions(allrows) // 32,
        "contrast_per_mode": {m: dict(d) for m, d in per_mode.items()},
        "adapter_finals_used_for_modes": sorted(m for m, u in use_adapter.items() if u),
        "contrast_floor": args.contrast_floor,
        "clean_floor": args.clean_floor,
        "turn_groups_with_touch_contrast": sum(
            1 for r in chosen if r.kind == "turn" and len(set(r.meta["touched"])) > 1
        ),
        "reward_spread_new": V7._summary([round(V8.spread(r.rewards), 4) for r in chosen]),
        "reward_mean_new": V7._summary([round(statistics.fmean(r.rewards), 4) for r in chosen]),
        "group_sizes_new": {k: dict(sorted(Counter(len(r.rewards) for r in chosen if r.kind == k).items())) for k in ("turn", "final")},
        "counts": dict(sorted(stats.items())),
        "share": args.share,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "seconds": round(time.monotonic() - t0, 1),
    }
    (out / f"{p}_v9.report.json").write_text(json.dumps(report, indent=1))
    return report


def write_new_only(args, new: list, per_mode: dict, use_adapter: dict, outcome: Counter, stats: Counter, t0) -> dict:
    """--new-only: every new group (no draw), shuffled, in <prefix>_v9new.rows.jsonl; per row, in
    <prefix>_v9new.meta.jsonl, its line number (`row`, from 0), kind, mode, turn and the sampler of each completion;
    and <prefix>_v9new.report.json."""
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = args.prefix
    rows = V7.shuffle(new, args.seed + 2)
    if rows and not V7.first_block_has_every_kind(rows):
        raise SystemExit("the first 200 rows miss a kind of row; try another --seed")
    V7.write_jsonl(out / f"{p}_v9new.rows.jsonl", rows)
    with open(out / f"{p}_v9new.meta.jsonl", "w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            f.write(json.dumps(dict(r.meta, row=i)) + "\n")
    by = lambda key: dict(sorted(Counter(key(r) for r in rows).items()))  # noqa: E731
    samplers = Counter()
    samplers_by = Counter()
    for r in rows:
        for s_ in r.meta["samplers"]:
            samplers[s_] += 1
            samplers_by[f"{r.kind}/{r.mode}/{s_}"] += 1
    spread_share = {}
    for kind, mode in sorted({(k, m) for k, m, _ in outcome}):
        cand = sum(n for (k, m, w), n in outcome.items() if (k, m) == (kind, mode) and not w.startswith(("too_few", "render", "too_long", "dropped")))
        kept = outcome[(kind, mode, "ok")]
        spread_share[f"{kind}/{mode}"] = {"candidates_with_2_usable": cand, "kept_spread_ge_0.05": kept,
                                          "share": round(kept / cand, 3) if cand else None}
    mixed = Counter()
    for r in rows:
        if r.kind == "final":
            mixed["both_samplers" if len(set(r.meta["samplers"])) > 1 else r.meta["samplers"][0] + "_only"] += 1
    report = {
        "prefix": p,
        "file": f"{p}_v9new.rows.jsonl",
        "rows": len(rows),
        "rows_by_kind": by(lambda r: r.kind),
        "rows_by_mode": by(lambda r: r.mode),
        "rows_by_kind_mode": {f"{k}/{m}": n for (k, m), n in sorted(Counter((r.kind, r.mode) for r in rows).items())},
        "turn_rows_by_turn": dict(sorted(Counter(r.meta["turn"] for r in rows if r.kind == "turn").items())),
        "completions": sum(len(r.rewards) for r in rows),
        "completions_by_sampler": dict(samplers),
        "completions_by_kind_mode_sampler": dict(sorted(samplers_by.items())),
        "final_rows_by_sampler_mix": dict(mixed),
        "groups_with_spread": spread_share,
        "turn_rows_with_touch_contrast": sum(1 for r in rows if r.kind == "turn" and len(set(r.meta["touched"])) > 1),
        "contrast_per_mode": {m: dict(d) for m, d in per_mode.items()},
        "adapter_finals": args.adapter_finals,
        "stage2": args.stage2,
        "adapter_finals_used_for_modes": sorted(m for m, u in use_adapter.items() if u),
        "clean_floor": args.clean_floor,
        "max_tokens": args.max_tokens,
        "reward_spread": V7._summary([round(V8.spread(r.rewards), 4) for r in rows]),
        "reward_mean": V7._summary([round(statistics.fmean(r.rewards), 4) for r in rows]),
        "group_sizes": {k: dict(sorted(Counter(len(r.rewards) for r in rows if r.kind == k).items())) for k in ("turn", "final")},
        "counts": dict(sorted(stats.items())),
        "seed": args.seed,
        "seconds": round(time.monotonic() - t0, 1),
    }
    (out / f"{p}_v9new.report.json").write_text(json.dumps(report, indent=1))
    report["files"] = {report["file"]: len(rows)}
    report.update(new_groups_built=len(rows), new_groups_used=len(rows), new_share_of_file=1.0, steps_one_pass_32=report["completions"] // 32)
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--adapter", required=True, help="chat adapter family (qwen, ministral)")
    ap.add_argument("--tokenizer", help="tokenizer id (default: the family's)")
    ap.add_argument("--a", nargs="+", required=True, help="stage A run folders (states-*.jsonl)")
    ap.add_argument("--b", nargs="*", default=[], help="stage B run folders (adapter finals)")
    ap.add_argument("--v8", type=Path, help="the v8 rows of the model (not needed with --new-only)")
    ap.add_argument("--new-only", action="store_true", help="write every new group alone (<prefix>_v9new.*)")
    ap.add_argument("--stage2", action="store_true",
                    help="second stage on the shipped adapter: turn groups with touch contrast only; source finals the "
                    "shipped adapter alone solves dropped; line finals capped at 4 base + 4 adapter, doubled when the "
                    "adapter's finals differ")
    ap.add_argument("--adapter-finals", choices=["fallback", "always"], default="fallback",
                    help="adapter finals join a final group only for low-contrast modes, or always")
    ap.add_argument("--tasks", required=True, type=Path)
    ap.add_argument("--exclude", required=True, type=Path)
    ap.add_argument("--dev", required=True, type=Path)
    ap.add_argument("--eval", required=True, type=Path)
    ap.add_argument("--dev-large", required=True, type=Path)
    ap.add_argument("--share", type=float, default=0.2)
    ap.add_argument("--clean-floor", type=float, default=0.05,
                    help="score floor of a turn that ran an operation and did not touch the bait (v9_alts.turn_score)")
    ap.add_argument("--contrast-floor", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--max-tokens", type=int, help="drop a new row whose prompt plus completion passes this many tokens")
    ap.add_argument("--out-dir", required=True, type=Path)
    a = ap.parse_args(argv)
    rep = build(a)
    print(json.dumps({k: rep[k] for k in ("files", "new_groups_built", "new_groups_used", "new_share_of_file", "completions_by_sampler", "steps_one_pass_32")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
