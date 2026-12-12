"""Audit of the v7 row files, from the rows themselves.

Every check reads what a row holds, not what the builder recorded about it:

- provenance of merged turns: every operation of the extra exploration completion is an operation of one of the
  model's samples in the same row (same tool, same single-operation arguments, as plan_ops splits a call);
- support of supported answers: every cited path and every cited line was shown in the row's own prompt, as the
  tool messages of that prompt show it (a line a `read` output numbered, or a `grep` match line `path:N: text`).
  The prompt is parsed independently of the tool records the builder used: each tool message is split into its
  operations' outputs by the headers scout.tools writes;
- left-out tasks: no row of a task in the excluded list (the large-repository slice, its repositories' other
  tasks, the dev tasks), of a dev or eval task, or of a repository of the slice, of dev or of eval;
- bait: no operation of a merged turn names a bait path (full path or file name) of its task's stored bait, and no
  supported answer cites one;
- the GRPO columns: canonical completions only, the extra index in range, rewards finite; the SFT rows end with an
  assistant message;
- with --no-merged (v7.1 files): no merged turn anywhere, that is no row whose extra alternative is a merged turn
  and no exploration row with an extra alternative at all.
- with --v8 (v8 files): also no row of a repository of a left-out task (from --tasks), every row with exactly the
  columns of scout.train.v7_rows.COLUMNS in that order, and no list column whose values are all null (pyarrow's
  JSON reader, Halo's loader, refuses a column of float lists next to null lists).

  python -m scout.train.v7_audit --rows v7/qwen9b_v7.grpo.rows.jsonl v7/qwen9b_v7.sft.rows.jsonl ... \\
      --groups round2/qwen9b_x1.groups.jsonl round2/qwen9b_x2_t34.groups.jsonl round2/qwen9b_f2.groups.jsonl \\
      --tasks train.jsonl --exclude v7/excluded_all.txt --dev dev.jsonl --eval eval.jsonl --dev-large v7/dev_large.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

from scout import grade as G
from scout.tools import op_header, plan_ops
from scout.train import merged_turns as MT

_HIT_RX = re.compile(r"^(.+?):(\d+): ")
_NUM_RX = re.compile(r"^(\d+): ")


def _args(fn: dict):
    a = fn.get("arguments")
    if isinstance(a, str):
        try:
            return json.loads(a or "{}")
        except ValueError:
            return None
    return a


def split_outputs(name: str, args, content: str) -> list:
    """[(single-operation arguments, output)] of one tool message, split by the headers scout.tools.format_ops
    writes; [] for a call that ran nothing (an error for the whole call)."""
    planned = plan_ops(name, args)
    if isinstance(planned, str) or not isinstance(content, str) or content.startswith("Error"):
        return []
    ops, _ = planned
    first = op_header(name, ops[0]) + "\n"
    if not content.startswith(first):
        return [(ops[0], content)] if len(ops) == 1 else []
    out = []
    pos = len(first)
    for i, op in enumerate(ops):
        nxt = content.find("\n\n" + op_header(name, ops[i + 1]) + "\n", pos) if i + 1 < len(ops) else -1
        if nxt < 0:
            body = content[pos:]
            note = body.rfind("\n\n[")
            if note >= 0 and body.endswith("not run.]"):
                body = body[:note]
            out.append((op, body))
            break
        out.append((op, content[pos:nxt]))
        pos = nxt + len("\n\n" + op_header(name, ops[i + 1]) + "\n")
    return out


def shown_in_prompt(messages: list) -> dict:
    """{path: line numbers} the prompt's tool messages show: read outputs' numbered lines and grep match lines."""
    shown: dict = {}
    pending = []
    for m in messages:
        role = m.get("role")
        if role == "assistant":
            pending = [((tc.get("function") or {}).get("name"), _args(tc.get("function") or {})) for tc in m.get("tool_calls") or []]
            continue
        if role != "tool":
            pending = []
            continue
        if not pending:
            continue
        name, args = pending.pop(0)
        content = m.get("content")
        if isinstance(content, list):  # content parts
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        if args is None:
            continue
        for op, out in split_outputs(name, args, content):
            if not isinstance(out, str) or out.startswith("Error"):
                continue
            if name == "read":
                path = op.get("path")
                if not isinstance(path, str) or out.startswith("Directory listing:") or out.startswith("[file has "):
                    continue
                p = G.normalize_path(path)
                for line in out.split("\n"):
                    mm = _NUM_RX.match(line)
                    if mm:
                        shown.setdefault(p, set()).add(int(mm.group(1)))
            elif name == "grep":
                for line in out.split("\n"):
                    mm = _HIT_RX.match(line)
                    if mm:
                        shown.setdefault(G.normalize_path(mm.group(1)), set()).add(int(mm.group(2)))
    return shown


def answer_supported(answer: str, prompt: list) -> tuple:
    """(ok, problems): every citation of the answer names a path and lines shown in the prompt."""
    shown = shown_in_prompt(prompt)
    entries = G.parse_answer(answer)
    problems = []
    if not entries:
        problems.append("no citation")
    for e in entries:
        p = G.normalize_path(e["path"])
        if e["start"] is None:
            problems.append(f"{p}: no range")
            continue
        missing = [x for x in range(e["start"], e["end"] + 1) if x not in shown.get(p, set())]
        if missing:
            problems.append(f"{p}:{e['start']}-{e['end']}: {len(missing)} lines not shown")
    return not problems, problems


def _content(msg: dict) -> str:
    c = msg.get("content")
    if isinstance(c, list):
        return "".join(p.get("text", "") for p in c if isinstance(p, dict))
    return c or ""


def check_grpo_row(row: dict, bait: dict | None = None) -> list:
    """Problems of one GRPO row (empty when it passes)."""
    out = []
    comps, rewards = row["completions"], row["rewards"]
    if len(comps) != len(rewards) or len(comps) < 2:
        out.append("size")
    if any(not isinstance(r, (int, float)) or not math.isfinite(r) for r in rewards):
        out.append("reward")
    if row.get("canonical") is None or not all(row["canonical"]):
        out.append("not canonical")
    idx = row.get("extra")
    if idx is None:
        return out
    if not 0 <= idx < len(comps):
        return out + ["extra index"]
    extra = comps[idx][-1]
    others = [c[-1] for k, c in enumerate(comps) if k != idx]
    terms = bait or ()
    if row.get("extra_kind") == "merged":
        if not MT.provenance_ok(extra, others):
            out.append("provenance")
        for name, args in MT.message_ops(extra):
            if any(t in json.dumps(args, ensure_ascii=False).lower() for t in terms):
                out.append(f"bait: {name}")
    elif row.get("extra_kind") == "supported":
        ok, problems = answer_supported(_content(extra), row["prompt"])
        if not ok:
            out.append("support: " + "; ".join(problems[:3]))
        cited = {G.normalize_path(e["path"]).lower() for e in G.parse_answer(_content(extra))}
        if any(c in terms for c in cited):
            out.append("bait: cited")
    else:
        out.append("extra kind")
    return out


def check_sft_row(row: dict, bait: dict | None = None, samples_of=None) -> list:
    """Problems of one SFT row. `samples_of(task, turn)` gives the sample messages of the matching group (for the
    provenance of a merged turn)."""
    conv = row["prompt"]
    if not conv or conv[-1].get("role") != "assistant":
        return ["last message"]
    last, prompt = conv[-1], conv[:-1]
    terms = bait or ()
    out = []
    if row.get("extra_kind") == "merged":
        samples = samples_of(row["task_id"], row["turn"]) if samples_of else None
        if samples is None:
            out.append("no group")
        elif not MT.provenance_ok(last, samples):
            out.append("provenance")
        for name, args in MT.message_ops(last):
            if any(t in json.dumps(args, ensure_ascii=False).lower() for t in terms):
                out.append(f"bait: {name}")
    elif row.get("extra_kind") == "supported":
        ok, problems = answer_supported(_content(last), prompt)
        if not ok:
            out.append("support: " + "; ".join(problems[:3]))
        if any(G.normalize_path(e["path"]).lower() in terms for e in G.parse_answer(_content(last))):
            out.append("bait: cited")
    else:
        out.append("extra kind")
    if not (row.get("reward") is not None and row.get("samples_mean") is not None and row["reward"] > row["samples_mean"]):
        out.append("not above the mean")
    return out


def read_groups(groups_paths) -> tuple:
    """({task id: bait terms} from the stored bait metadata of the groups files (records or final states),
    {(task id, turn): the messages of every stored branch of that exploration group})."""
    baits, branches = {}, {}
    for p in groups_paths:
        index = MT.index_records(p)
        for tid, off in index.items():
            rec = MT.read_at(p, off)
            meta = rec.get("bait") if "bait" in rec else (rec.get("state") or {}).get("bait")
            terms, _ = MT.bait_terms(meta)
            if terms:
                baits.setdefault(tid, set()).update(terms)
            for g in rec.get("groups") or []:
                branches[(tid, g["turn"])] = [b["message"] for b in g["branches"]]
    return baits, branches


def _ids_and_repos(path) -> tuple:
    ids, repos = set(), set()
    if not path:
        return ids, repos
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                t = json.loads(line)
                ids.add(t["id"])
                repos.add(t["repo"])
    return ids, repos


def merged_problems(row: dict, kind: str) -> list:
    """A merged turn in a row of a file that must have none (v7.1)."""
    if row.get("extra_kind") == "merged":
        return ["merged turn"]
    if kind == "grpo" and row.get("turn") is not None and row.get("extra") is not None:
        return ["extra in an exploration row"]
    if kind == "sft" and row.get("extra_kind") != "supported":
        return ["sft row not a supported answer"]
    return []


def v8_problems(row: dict, columns) -> list:
    """Column problems of a v8 row: the exact column list, and no all-null list."""
    out = []
    if list(row) != list(columns):
        out.append("columns")
    for k, v in row.items():
        if isinstance(v, list) and v and all(x is None for x in v):
            out.append(f"all-null list: {k}")
    return out


def audit_file(path, kind, excluded, banned_ids, banned_repos, repo_of, baits, samples_of=None, no_merged=False, columns=None) -> dict:
    c = Counter()
    bad = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            c["rows"] += 1
            tid = row["task_id"]
            probs = []
            if tid in excluded:
                probs.append("excluded task")
            if tid in banned_ids:
                probs.append("dev, eval or slice task")
            if repo_of.get(tid) in banned_repos or tid not in repo_of:
                probs.append("banned or unknown repository")
            if no_merged:
                probs += merged_problems(row, kind)
            if columns is not None:
                probs += v8_problems(row, columns)
            c[f"kind_{'final' if row.get('turn') is None else 't' + str(row['turn'])}"] += 1
            if kind == "sft":
                if row.get("extra_kind"):
                    probs += check_sft_row(row, baits.get(tid), samples_of)
                    c[f"checked_{row['extra_kind']}"] += 1
            else:
                probs += check_grpo_row(row, baits.get(tid))
                if row.get("extra") is not None:
                    c[f"checked_{row.get('extra_kind')}"] += 1
            if probs:
                c["failed"] += 1
                if len(bad) < 20:
                    bad.append({"line": n, "task_id": tid, "turn": row.get("turn"), "problems": probs})
    return {"counts": dict(c), "failures": bad}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=Path, nargs="+", required=True)
    ap.add_argument("--groups", type=Path, nargs="+", required=True, help="groups files, for the stored baits")
    ap.add_argument("--tasks", type=Path, required=True, help="train.jsonl (task id to repository)")
    ap.add_argument("--exclude", type=Path, required=True)
    ap.add_argument("--dev", type=Path, required=True)
    ap.add_argument("--eval", type=Path, required=True)
    ap.add_argument("--dev-large", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--no-merged", action="store_true", help="fail any merged turn (v7.1 files)")
    ap.add_argument("--v8", action="store_true", help="v8 files: repositories of left-out tasks, exact columns, no all-null list")
    args = ap.parse_args(argv)
    excluded = MT.read_ids(args.exclude)
    dev_ids, dev_repos = _ids_and_repos(args.dev)
    ev_ids, ev_repos = _ids_and_repos(args.eval)
    sl_ids, sl_repos = _ids_and_repos(args.dev_large)
    repo_of = {}
    with open(args.tasks, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                t = json.loads(line)
                repo_of[t["id"]] = t["repo"]
    banned_repos = dev_repos | ev_repos | sl_repos
    columns = None
    if args.v8:
        from scout.train.v7_rows import COLUMNS

        columns = COLUMNS
        banned_repos |= {repo_of[i] for i in excluded if i in repo_of}
    baits, branches = read_groups(args.groups)
    report = {"baited_tasks_known": len(baits), "exploration_groups_known": len(branches), "files": {}}
    for p in args.rows:
        kind = "sft" if ".sft" in p.name else "grpo"
        report["files"][p.name] = audit_file(
            p,
            kind,
            excluded,
            dev_ids | ev_ids | sl_ids,
            banned_repos,
            repo_of,
            baits,
            lambda t, u: branches.get((t, u)),
            no_merged=args.no_merged,
            columns=columns,
        )
        print(p.name, json.dumps(report["files"][p.name]["counts"]), flush=True)
    if args.out:
        args.out.write_text(json.dumps(report, indent=1))
    return 1 if any(f["counts"].get("failed") for f in report["files"].values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
