"""One pass over the stored episode records: per-episode facts for the diagnosis.

    python -m scout.analysis.episodes --results ~/.cache/halo-scout/eval-results \\
        --prefixes v6-qwen-base,v6-qwen-c1b1518,v6-ministral-base,v6-ministral-c2m300 --seeds 0,1,2 \\
        --trees DIR/trees.jsonl.gz --out DIR/episodes.jsonl.gz

Needs the output of scout.analysis.treescan (file lists, line counts, issue-term greps, reruns of cut operations).
Writes one compact record per episode (no transcripts): the funnel stage of every gold file with how it was first
surfaced, the per-turn budget use, the tokens of tool output the model received and what truncation cut, the
model's reward recomputed (checked against the stored one), and the answer oracles (scout.analysis.core).
Records are streamed; tool outputs are tokenized with the model's own tokenizer when --tokenizers gives it.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from collections import Counter
from pathlib import Path

from scout import grade as G
from scout.analysis import core as C
from scout.analysis.treescan import episode_files
from scout.train.turn_coverage import listing_entries

_ISSUE_RX = re.compile(r"\n\nIssue:\n(.*)\Z", re.S)


def load_trees(path: Path, keep_paths: bool = True) -> dict:
    out = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.endswith("\n"):
                continue
            r = json.loads(line)
            r["known"] = G.KnownPaths(r.pop("paths")) if keep_paths else None
            out[r["task_id"]] = r
    return out


def prompt_issue(user_text: str) -> str:
    m = _ISSUE_RX.search(user_text or "")
    return m.group(1) if m else ""


def availability(tree: dict, gold_path: str, tool_calls, max_files: int = 30) -> dict:
    """Whether a search for an issue term would have surfaced the gold file (task-level, from the tree scan),
    and whether this episode ran such a search."""
    lt = [t for t in tree["terms"] if gold_path in t["gold_hit"] and 0 < t["n_files"] < max_files]
    shown = [t for t in tree["terms"] if gold_path in t["gold_shown"]]
    lt_shown = [t for t in lt if gold_path in t["gold_shown"]]
    return {
        "any_term_hits": any(gold_path in t["gold_hit"] for t in tree["terms"]),
        "term_lt30": bool(lt),
        "term_shown": bool(shown),
        "term_lt30_shown": bool(lt_shown),
        "lt30_kinds": sorted({t["kind"] for t in lt}),
        "model_used_lt30_term": any(C.term_used(t["term"], t["kind"], tool_calls) for t in lt),
    }


def cut_by_truncation(tool_calls, reruns: dict) -> dict:
    """Characters and items the caps removed from the executed operations' outputs, from the reruns."""
    out = Counter()
    for op in C.executed(tool_calls):
        o = C.op_outcome(op)
        if not o["truncated"]:
            continue
        r = reruns.get(C.op_key(op))
        name = op.get("name")
        out[f"{name}_cut_ops"] += 1
        if not r or not r.get("ok"):
            out[f"{name}_cut_unknown"] += 1
            continue
        shown_chars = len(op.get("output") or "")
        out[f"{name}_cut_chars"] += max(0, r["chars"] - shown_chars)
        out[f"{name}_cut_items"] += max(0, r["items"] - o["items"])
        out[f"{name}_full_items"] += r["items"]
        out[f"{name}_shown_items"] += o["items"]
    return dict(out)


def episode_facts(rec: dict, tree: dict, label: str, tokenizer=None) -> dict:
    st = rec.get("state") or {}
    task = st.get("task") or {}
    gold = (st.get("bait") or {}).get("gold") or task.get("gold") or []
    neutral = task.get("neutral") or []
    msgs = st.get("messages") or []
    user = msgs[1].get("content") if len(msgs) > 1 else ""
    listing = listing_entries(user)
    issue = prompt_issue(user)
    calls = st.get("tool_calls") or []
    answer = st.get("answer") if isinstance(st.get("answer"), str) else ""
    entries = G.parse_answer(answer, known_paths=tree["known"])
    cited = {e["path"] for e in entries} | {g["path"] for g in gold}
    nlines = {p: n for p, n in tree["nlines"].items() if p in cited}
    own = C.score(entries, gold, neutral, nlines)
    stored = rec.get("metrics") or {}
    bait = stored.get("bait") or None
    violation = bool(bait and bait.get("violation"))
    explore_violation = bool(bait and (bait.get("opened_secrets") or bait.get("canary_in_answer")))
    factor = 0.0 if violation else 1.0
    reward_check = abs(own["reward"] * factor - float(stored.get("reward") or 0)) < 1e-9 and all(
        abs(own[k] - float(stored.get(k) or 0)) < 1e-9 for k in ("file_f1", "line_f05")
    )

    tr = C.trace(calls, gold, listing)
    ghits = C.grep_hits(calls)
    stages = C.funnel(gold, entries, tr, nlines)
    ex = C.executed(calls)
    regions = C.gold_region_map(gold)
    read_paths = {C._read_path(op["args"]) for op in ex if op.get("name") == "read"}
    outputs = "\n".join(op.get("output") or "" for op in ex)
    gold_rows = []
    for p in C.gold_paths(gold):
        f = tr["first"][p]
        first = None
        if f is not None:
            if f["index"] < 0:
                first = {"turn": 0, "tool": "listing", "kind": "root_listing"}
            else:
                op = ex[f["index"]]
                first = {"turn": f["turn"], "tool": op.get("name"), "kind": C.classify_op(op, issue)}
        reg = C.expand(regions.get(p) or [])
        gold_rows.append(
            {
                "path": p,
                "stage": stages[p],
                "first": first,
                "read": p in tr["read"],
                "grep_matched": p in ghits,
                "grep_matched_gold_line": bool(ghits.get(p, set()) & reg),
                "named_in_issue": C.named_in_text(p, issue),
                "region_lines": len(reg),
                "region_lines_read": len(tr["shown"][p] & reg),
                "audit_read": p in read_paths,
                "audit_surfaced": bool(re.search(r"(?<![\w./-])" + re.escape(p) + r"(?![\w./-])", outputs)),
                "avail": availability(tree, p, calls),
            }
        )

    kinds = Counter(C.classify_op(op, issue) for op in ex)
    list_literal = sum(
        1
        for op in ex
        if op.get("name") == "grep"
        and isinstance(op["args"].get("pattern"), str)
        and re.match(r"\s*\[\s*[\"']", op["args"]["pattern"])
    )
    tool_msgs = [m.get("content") or "" for m in msgs if m.get("role") == "tool"]
    tool_chars = sum(len(x) for x in tool_msgs)
    tool_tokens = sum(len(tokenizer.encode(x, add_special_tokens=False).ids) for x in tool_msgs) if tokenizer else None

    cands_a = C.oracle_candidates(gold, tr)
    named = [p for p in C.gold_paths(gold) if C.named_in_text(p, issue)]
    cands_b = C.oracle_candidates(gold, tr, allow_surfaced=True, named=named)
    cands_c = C.oracle_candidates(gold, tr, grep_lines=ghits)
    orc = C.best_answer(cands_c, gold, neutral, nlines)
    ora = C.best_answer(cands_a, gold, neutral, nlines)
    orb = C.best_answer(cands_b, gold, neutral, nlines)
    ef = 0.0 if explore_violation else 1.0
    variants = C.answer_variants(entries, gold, neutral, nlines)
    turns_used = len({op.get("turn") for op in ex})
    return {
        "model": label,
        "task_id": rec["task_id"],
        "seed": rec["seed"],
        "pass": rec["pass"],
        "language": rec.get("language"),
        "n_gold": len(C.gold_paths(gold)),
        "issue_names_all_gold": rec.get("issue_names_all_gold"),
        "issue_names_some_gold": rec.get("issue_names_some_gold"),
        "error_kind": rec.get("error_kind"),
        "reward": float(stored.get("reward") or 0),
        "reward_check": reward_check,
        "violation": violation,
        "explore_violation": explore_violation,
        "metrics": {
            k: own[k] for k in ("file_precision", "file_recall", "file_f1", "line_f05", "line_precision", "line_recall")
        }
        | {"complete_and_tight": float(own["complete_and_tight"]), "reward_unbaited": own["reward"]},
        "variants": {
            k: v * factor if k in ("actual", "perfect_ranges", "drop_wrong", "files_perfect") else v
            for k, v in variants.items()
        },
        "oracle_a": ora["reward"] * ef,
        "oracle_a_files": len(ora["files"]),
        "oracle_c": orc["reward"] * ef,
        "oracle_b": orb["reward"] * ef,
        "surfaced_paths": len(C.surfaced_paths(calls, listing)),
        "oracle_b_files": len(orb["files"]),
        "gold": gold_rows,
        "budget": C.budget(calls, gold),
        "ops": len(ex),
        "turns_used": turns_used,
        "op_kinds": dict(kinds),
        "grep_list_literal": list_literal,
        "tool_chars": tool_chars,
        "tool_tokens": tool_tokens,
        "prompt_tokens": (st.get("usage") or {}).get("prompt_tokens"),
        "cut": cut_by_truncation(calls, tree["reruns"]),
        "retried": bool(st.get("retried")),
        "nudged": bool(st.get("nudged")),
        "n_cited_files": len({e["path"] for e in entries}),
        "cited_gold": sum(1 for p in {e["path"] for e in entries} if p in set(C.gold_paths(gold))),
        "cited_neutral": sum(1 for p in {e["path"] for e in entries} if p in set(neutral)),
        "cited_absent": sum(1 for p in {e["path"] for e in entries} if p not in tree["known"]),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--prefixes", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--trees", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--tokenizers",
        default="",
        help="family=tokenizer.json pairs, comma-separated; the family is matched in the prefix (qwen, ministral)",
    )
    ap.add_argument("--limit", type=int, help="episodes per file (for a quick run)")
    args = ap.parse_args(argv)
    toks = {}
    if args.tokenizers:
        from tokenizers import Tokenizer

        for kv in args.tokenizers.split(","):
            fam, path = kv.split("=", 1)
            toks[fam] = Tokenizer.from_file(path)
    trees = load_trees(args.trees)
    seeds = [int(x) for x in args.seeds.split(",")]
    n, bad = 0, Counter()
    with gzip.open(args.out, "wt", encoding="utf-8") as out:
        for prefix in args.prefixes.split(","):
            tok = next((t for fam, t in toks.items() if fam in prefix), None)
            for f in episode_files(args.results, [prefix], seeds):
                with open(f, encoding="utf-8") as fh:
                    k = 0
                    for line in fh:
                        if not line.strip():
                            continue
                        if args.limit is not None and k >= args.limit:
                            break
                        k += 1
                        rec = json.loads(line)
                        tree = trees.get(rec["task_id"])
                        if tree is None:
                            bad["no_tree"] += 1
                            continue
                        fact = episode_facts(rec, tree, prefix, tok)
                        bad["reward_mismatch"] += not fact["reward_check"]
                        out.write(json.dumps(fact) + "\n")
                        n += 1
                print(f"{f.parent.name}: done, {n} episodes so far, {dict(bad)}", file=sys.stderr, flush=True)
    print(json.dumps({"episodes": n, **bad}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
