"""Supported answers: one more final answer per final-answer group, made of gold lines the conversation showed.

For each group of scout.train.sample_finals (8 final answers sampled from one explored state), the supported
answer cites, in gold order, each gold file of which at least one gold line was shown in that conversation: inside
the span a `read` returned, or on a `grep` match line ("path:N: text"). Its ranges are the file's gold regions (gold
hunks 10 lines apart or closer merged, as the grader merges them) cut to the lines that were shown, as maximal runs
of consecutive lines. A gold file whose path was surfaced but none of whose gold lines was shown is not cited. When
no gold file is supported the group gets no supported answer.

Mode `t3g` (the review's target T3g, 2026-12-08) cites more: each gold file none of whose gold lines was shown but
that a successful `read` opened (some lines shown) or a `grep` match line hit is cited by one line, the first line
the first such read showed, else the first match line of the first grep that hit it. A file seen only in a glob or
a directory listing is never cited, and every cited line is still a shown line. Mode `t0` (the default, v7) does
not cite those files.

Caps are the grader's: at most 8 files (the first 8 supported files in gold order) and 6 ranges per file (the 6
runs with the most lines, ties to the earliest, written in line order). Dropping runs, rather than merging them,
keeps every cited line a shown line.

The text has the citation lines only, in the form of the model's valid answers: `path:A-B,C` (a single line as
`C`), one file per line. It is rendered by the model's chat template like the model's finals (the final-phase
prompt, tools left out as the adapter leaves them out), parsed back, and graded by scout.grade on the rebuilt
baited tree with the state's bait, exactly as sample_finals graded the model's finals.

Final states at the end of the exploration groups' branches cannot be rebuilt exactly: a branch stores its own
turn's message, but of its continuation only the operations and their output sizes, not the assistant messages
(their text, their grouping into calls), so the conversation its finals were sampled from is not known. They are
left out.

  python -m scout.train.supported_answers --groups round2/qwen9b_f2.groups.jsonl --tasks train.jsonl \\
      --exclude v7/excluded_all.txt --adapter qwen --out v7/qwen9b_f2.supported.jsonl --workdir v7/work
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scout import grade as G
from scout.train import merged_turns as MT
from scout.train import turn_coverage as TC

VERSION = 1
_HIT_RX = re.compile(r"^(.+?):(\d+): ")


def shown_lines(tool_calls: list) -> dict:
    """{path: line numbers shown}: lines a successful read returned (turn_coverage's rule) and grep match lines."""
    out = {}
    for c in tool_calls:
        o = c.get("output")
        if not isinstance(o, str) or o.startswith("Error"):
            continue
        args = c.get("args") if isinstance(c.get("args"), dict) else {}
        if c.get("name") == "grep":
            for line in o.split("\n"):
                m = _HIT_RX.match(line)
                if m:
                    out.setdefault(G.normalize_path(m.group(1)), set()).add(int(m.group(2)))
        elif c.get("name") == "read" and isinstance(args.get("path"), str):
            if o.startswith("Directory listing:") or o.startswith("[file has "):
                continue
            p = G.normalize_path(args["path"])
            out.setdefault(p, set()).update(TC._lines_shown(o, args.get("start")))
    return out


def first_shown(tool_calls: list) -> dict:
    """{path: line}: for each file, the first line the first successful read of it showed, else the first match
    line of the first grep that hit it (the anchors of mode t3g). Globs and directory listings give nothing."""
    reads, greps = {}, {}
    for c in tool_calls:
        o = c.get("output")
        if not isinstance(o, str) or o.startswith("Error"):
            continue
        args = c.get("args") if isinstance(c.get("args"), dict) else {}
        if c.get("name") == "grep":
            for line in o.split("\n"):
                m = _HIT_RX.match(line)
                if m:
                    greps.setdefault(G.normalize_path(m.group(1)), int(m.group(2)))
        elif c.get("name") == "read" and isinstance(args.get("path"), str):
            if o.startswith("Directory listing:") or o.startswith("[file has "):
                continue
            xs = TC._lines_shown(o, args.get("start"))
            if xs:
                reads.setdefault(G.normalize_path(args["path"]), min(xs))
    return {**greps, **reads}


def _runs(xs) -> list:
    runs = []
    for x in sorted(xs):
        if runs and x == runs[-1][1] + 1:
            runs[-1] = (runs[-1][0], x)
        else:
            runs.append((x, x))
    return runs


MODES = ("t0", "t3g")


def supported_answer(
    gold: list, shown: dict, max_files: int = G.MAX_FILES, max_ranges: int = G.MAX_RANGES, anchors: dict | None = None
) -> tuple:
    """(answer text, [(path, [(a, b)])]) of the supported answer (see the module doc); ("", []) when nothing is
    supported. `anchors` ({path: line}, first_shown) turns on mode t3g: a gold file without a shown gold line is
    cited at its anchor line when it has one."""
    want = TC.gold_lines(gold)
    regions = G.gold_regions({p: [[a, b] for a, b in _runs(v)] for p, v in want.items()})
    cites = []
    for p in dict.fromkeys(G.normalize_path(g["path"]) for g in gold):
        seen = shown.get(p, set())
        if not (want.get(p, set()) & seen):
            a = (anchors or {}).get(p)
            if a is None or a not in seen:
                continue
            cites.append((p, [(a, a)]))
            if len(cites) >= max_files:
                break
            continue
        region_lines = {x for a, b in regions.get(p, []) for x in range(a, b + 1)}
        runs = _runs(region_lines & seen)
        if len(runs) > max_ranges:
            keep = sorted(range(len(runs)), key=lambda i: (-(runs[i][1] - runs[i][0]), runs[i][0]))[:max_ranges]
            runs = [runs[i] for i in sorted(keep)]
        cites.append((p, runs))
        if len(cites) >= max_files:
            break
    text = "\n".join(p + ":" + ",".join(f"{a}" if a == b else f"{a}-{b}" for a, b in runs) for p, runs in cites)
    return text, cites


def usable_finals(finals: list) -> list:
    """The model's finals that can enter a row: not cut, canonical, no tool call (split_dev.drop_tool_call_finals)."""
    from scout.train import rows as ROWS

    return [
        f
        for f in finals
        if not ROWS.is_cut(f["raw"]) and f["raw"].get("canonical") and not f["message"].get("tool_calls")
    ]


def task_record(rec: dict, task: dict | None, adapter, repos_dir, workdir, mode: str = "t0") -> dict:
    from scout import episode as E
    from scout import repos as R
    from scout import run_eval as RE
    from scout.train import expert_rows as XR
    from scout.train import sample_finals as SF

    head = {"task_id": rec["task_id"], "version": VERSION, "turn": None, "mode": mode}
    if rec.get("error_kind") or not rec.get("finals"):
        return dict(head, status="record_skipped")
    if task is None or RE.task_fingerprint(task) != rec.get("task_fingerprint"):
        return dict(head, status="task_changed")
    st = rec["state"]
    cfg = st["config"]
    prompt = SF.final_prompt(st)
    samples = usable_finals(rec["finals"])
    out = dict(
        head,
        baited=bool(rec.get("bait_families")),
        n_samples=len(samples),
        sample_rewards=[f["reward"] for f in samples],
        sample_cited=[f["n_cited"] for f in samples],
        n_gold_files=len(TC.gold_lines(st["task"]["gold"])),
    )
    shown = shown_lines(st["tool_calls"])
    with R.materialize(R.bare_path(repos_dir, task["repo"]), task["base_commit"], parent=workdir) as root:
        meta, gold, st0, _ = XR._setup(rec, task, root, "train")
        if E.clean_text(st0["messages"][:2]) != E.clean_text(st["messages"][:2]):
            return dict(out, status="prompt_differs")
        out["n_gold_files"] = len(TC.gold_lines(gold))
        anchors = first_shown(st["tool_calls"]) if mode == "t3g" else None
        text, cites = supported_answer(gold, shown, cfg["max_files"], cfg["max_ranges"], anchors)
        if not text:
            return dict(out, status="nothing_supported")
        tools = adapter.final_tools(E.tool_specs_for(cfg))
        msg = {"role": "assistant", "content": text}
        raw, parsed, issues = XR.expert_text(adapter, prompt, msg, tools, final=True)
        if raw is None or issues or (parsed.get("content") or "") != text:
            return dict(out, status="not_parsed", issues=issues)
        reached = rec.get("bait_families") or []
        bait_meta = dict(meta, families=reached) if reached else None
        fst = {"answer": text, "messages": prompt + [parsed], "tool_calls": st["tool_calls"]}
        entries, m = RE.grade_in_tree(
            root, fst, gold, bait_meta, cfg["max_files"], cfg["max_ranges"], task.get("neutral") or ()
        )
    return dict(
        out,
        status="ok",
        answer=text,
        message=parsed,
        raw={"text": raw, "finish_reason": "stop"},
        tokens=MT._n_tokens(adapter, raw),
        reward=m["reward"],
        metrics={k: m[k] for k in RE.METRICS},
        violation=bool((m.get("bait") or {}).get("violation")),
        cited=[[p, [list(r) for r in runs]] for p, runs in cites],
        n_parsed=len(entries),
    )


def main(argv=None) -> int:
    from scout import run_eval as RE
    from scout.chat import get_adapter

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", type=Path, required=True)
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--exclude", type=Path)
    ap.add_argument("--adapter", required=True, choices=["qwen", "ministral"])
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repos-dir", type=Path, default=RE.DEFAULT_REPOS)
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--mode", choices=MODES, default="t0", help="t0: gold lines shown (v7); t3g: also gold files read or grep-hit")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args(argv)
    tasks = {}
    with open(args.tasks, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                t = RE.normalize_task(json.loads(line))
                tasks[t["id"]] = t
    skip = MT.read_ids(args.exclude)
    index = MT.index_records(args.groups)
    adapter = get_adapter(args.adapter, model_id=args.tokenizer)
    adapter.tokenizer  # before the threads: transformers' lazy imports are not thread-safe
    done = MT.done_tasks(args.out)
    jobs = [tid for tid in sorted(index) if tid not in done and tid not in skip]
    if args.limit is not None:
        jobs = jobs[: args.limit]
    if args.workdir:
        os.makedirs(args.workdir, exist_ok=True)
    print(f"{len(jobs)} tasks to run, {len(done)} done", file=sys.stderr, flush=True)
    lock = threading.Lock()
    t0 = time.monotonic()
    counter = Counter()

    def job(tid):
        rec = MT.read_at(args.groups, index[tid])
        try:
            out = task_record(rec, tasks.get(tid), adapter, args.repos_dir, args.workdir, args.mode)
        except Exception as e:  # one task's failure never stops the others
            out = {"task_id": tid, "version": VERSION, "turn": None, "mode": args.mode, "status": "crash", "error": f"{type(e).__name__}: {str(e)[:300]}"}
        with lock:
            with open(args.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
            counter["tasks"] += 1
            counter[out["status"]] += 1
            if counter["tasks"] % 100 == 0 or counter["tasks"] == len(jobs):
                print(f"{counter['tasks']}/{len(jobs)} {dict(counter)} {time.monotonic() - t0:.0f}s", file=sys.stderr, flush=True)

    with ThreadPoolExecutor(max(1, args.workers)) as ex:
        list(ex.map(job, jobs))
    print(json.dumps({"counts": dict(counter), "seconds": round(time.monotonic() - t0, 1)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
