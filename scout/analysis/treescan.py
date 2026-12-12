"""One pass over the eval pack's trees, for the facts the episode records do not hold.

    python -m scout.analysis.treescan --results ~/.cache/halo-scout/eval-results \\
        --prefixes v6-qwen-base,v6-qwen-c1b1518,v6-ministral-base,v6-ministral-c2m300 --seeds 0,1,2 \\
        --pack ~/.cache/halo-scout/eval_pack --out DIR/trees.jsonl.gz

First it streams the episode records and collects, per task, the gold and cited paths and the grep, glob and
read operations whose output was cut (more than 60 matches, more than 80 paths, a read of more than 200 lines).
Then, task by task, it streams the tree archive (nothing is written to disk) and records:

  paths     every regular file of the tree (to parse answers as the grader did)
  nlines    line counts of the gold and cited files (as the grader counts them)
  terms     for each search term taken from the issue (scout.analysis.core.issue_terms): how many files a
            literal grep for it matches over the whole tree (within grep's scan budget, in the tools' file
            order), which gold files it matches, and which of those the tool's first 60 match lines would show;
            a path term is looked up as a file name (glob), capped at 80 paths
  reruns    for each cut operation: the full number of matches (or paths, or lines) and the characters the
            uncut output would have had

Each task runs in a forked child process with a time limit, one at a time. Resumable: tasks already in the
output are skipped.
"""

from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing as mp
import re
import sys
import tarfile
import time
from pathlib import Path

from scout import grade as G
from scout import tools as T
from scout.analysis import core as C

RERUN_MATCH_CAP = 200_000  # matches counted per rerun at most


def walk_key(path: str) -> tuple:
    """Sort key giving the order of Tools.iter_files: a directory's files before its subdirectories."""
    parts = path.split("/")
    return tuple((1, x) for x in parts[:-1]) + ((0, parts[-1]),)


def episode_files(results: Path, prefixes, seeds) -> list:
    out = []
    for pre in prefixes:
        for s in seeds:
            out += sorted((results / f"{pre}-s{s}").glob("episodes-*.jsonl"))
    return out


def prescan(files) -> dict:
    """{task_id: {"needed": set of paths, "ops": {key: op}}} from the episode records, streamed."""
    tasks: dict = {}
    for f in files:
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                st = r.get("state") or {}
                t = tasks.setdefault(r["task_id"], {"needed": set(), "ops": {}})
                t["needed"] |= {g["path"] for g in st.get("task", {}).get("gold") or []}
                t["needed"] |= set(r.get("cited_paths") or [])
                for op in C.executed(st.get("tool_calls")):
                    if op.get("name") in ("grep", "glob", "read") and C.op_outcome(op)["truncated"]:
                        k = C.op_key(op)
                        t["ops"].setdefault(k, {"name": op["name"], "args": op["args"]})
    return tasks


def load_tree(archive: Path) -> tuple:
    """(all regular file paths, {path: line count}, {path: text} of the files grep reads) from a tar.gz,
    streamed. Text files are those the tools read: at most 1 MB, no NUL byte in the first 8 KB."""
    paths, nlines, texts = [], {}, {}
    with tarfile.open(archive, "r|gz") as tf:
        for m in tf:
            if not m.isreg():
                continue
            p = G.normalize_path(m.name)
            if ".git" in p.split("/"):
                continue
            paths.append(p)
            data = tf.extractfile(m).read()
            nlines[p] = data.count(b"\n") + (1 if data and not data.endswith(b"\n") else 0)
            if len(data) <= T.MAX_FILE_BYTES and b"\0" not in data[:8192]:
                texts[p] = data.decode("utf-8", errors="replace").replace("\r\n", "\n")
    paths.sort(key=walk_key)
    return paths, nlines, texts


def scan_order(paths, texts, flt=None) -> list:
    """[(path, text or None)] a grep with file filter `flt` reads, within the tools' scan budget, and whether
    the budget cut it."""
    out, files, chars = [], 0, 0
    for p in paths:
        if not T.Tools._filter_matches(p, flt):
            continue
        if files >= T.MAX_SCAN_FILES or chars >= T.MAX_SCAN_BYTES:
            return out, True
        files += 1
        txt = texts.get(p)
        if txt is not None:
            chars += len(txt)
        out.append((p, txt))
    return out, False


def term_scan(term: str, kind: str, order: list, cut: bool, paths, gold, max_matches=60, max_paths=80) -> dict:
    """Files a literal grep (or, for a path, a file-name glob) for the term matches, and the gold files among
    them and among what the tool would show."""
    if kind == "path":
        hits = [p for p in paths if p == term or p.endswith("/" + term)]
        if not hits:
            base = term.rsplit("/", 1)[-1]
            hits = [p for p in paths if p.rsplit("/", 1)[-1] == base]
        shown = hits[:max_paths]
        return {
            "term": term,
            "kind": kind,
            "n_files": len(hits),
            "gold_hit": [g for g in gold if g in hits],
            "gold_shown": [g for g in gold if g in shown],
            "budget_cut": False,
        }
    n_files, n_lines, shown = 0, 0, set()
    gold_hit = []
    for p, txt in order:
        if txt is None or term not in txt:
            continue
        k = sum(1 for line in txt.split("\n") if term in line)
        if not k:
            continue
        n_files += 1
        if p in gold:
            gold_hit.append(p)
        if n_lines < max_matches:
            shown.add(p)
        n_lines += k
    return {
        "term": term,
        "kind": kind,
        "n_files": n_files,
        "n_lines": n_lines,
        "gold_hit": gold_hit,
        "gold_shown": [g for g in gold_hit if g in shown],
        "budget_cut": cut,
    }


def rerun(op: dict, paths, texts, nlines) -> dict:
    """Full size of a cut operation's output: matches, files and characters without the caps."""
    name, a = op["name"], op["args"]
    if name == "grep":
        pat = a.get("pattern")
        if not isinstance(pat, str) or not pat:
            return {"ok": False}
        g = T.grep_glob(a)
        try:
            flt = T._clean_pattern(g) if isinstance(g, str) and g else None
        except T._Reject:
            return {"ok": False}
        try:
            rx = re.compile(pat)
        except re.error:
            pat = re.escape(pat)
            rx = re.compile(pat)
        pre = None if ("\\A" in pat or "\\Z" in pat) else re.compile(pat, rx.flags | re.M)
        order, cut = scan_order(paths, texts, flt)
        n, chars, files, capped = 0, 0, 0, False
        for p, txt in order:
            if txt is None or (pre is not None and not pre.search(txt)):
                continue
            k0 = n
            for i, line in enumerate(T.split_lines(txt), 1):
                if rx.search(line):
                    n += 1
                    chars += len(f"{p}:{i}: {line.rstrip()[: T.MAX_LINE_CHARS]}") + 1
            files += n > k0
            if n >= RERUN_MATCH_CAP:
                capped = True
                break
        return {"ok": True, "items": n, "files": files, "chars": chars, "capped": capped, "budget_cut": cut}
    if name == "glob":
        pat = a.get("pattern")
        if not isinstance(pat, str) or not pat.strip():
            return {"ok": False}
        try:
            pat = T._clean_pattern(pat).rstrip("/")
            rx = re.compile(T.glob_to_regex(pat))
        except (T._Reject, re.error):
            return {"ok": False}
        dirs = sorted({"/".join(p.split("/")[:i]) for p in paths for i in range(1, p.count("/") + 1)})
        hits = [d + "/" for d in dirs if rx.fullmatch(d)] + [p for p in paths if rx.fullmatch(p)]
        return {"ok": True, "items": len(hits), "chars": sum(len(h) + 1 for h in hits), "capped": False}
    if name == "read":
        p = C._read_path(a)
        txt = texts.get(p)
        if txt is None:
            return {"ok": False}
        lines = T.split_lines(txt)
        try:
            start = max(1, int(a.get("start") or 1))
            end = int(a["end"]) if a.get("end") not in (None, "") else None
        except (TypeError, ValueError):
            return {"ok": False}
        if end is None or end < start:
            return {"ok": False}
        last = min(end, len(lines))
        want = range(start, last + 1)
        return {
            "ok": True,
            "items": len(want),
            "chars": sum(len(f"{i}: {lines[i - 1].rstrip()[: T.MAX_LINE_CHARS]}") + 1 for i in want),
            "capped": False,
        }
    return {"ok": False}


def task_record(task: dict, archive: Path, info: dict) -> dict:
    t0 = time.monotonic()
    paths, nlines, texts = load_tree(archive)
    gold = C.gold_paths(task["gold"])
    issue = (task.get("issue_text") or "")[:8000]
    order, cut = scan_order(paths, texts)
    terms = [term_scan(t, k, order, cut, paths, gold) for t, k in C.issue_terms(issue)]
    reruns = {k: rerun(op, paths, texts, nlines) for k, op in info["ops"].items()}
    needed = (set(info["needed"]) | set(gold)) & set(nlines)
    return {
        "task_id": task["id"],
        "n_files": len(paths),
        "n_text_files": len(texts),
        "text_chars": sum(len(x) for x in texts.values()),
        "whole_tree_scan_cut": cut,
        "paths": paths,
        "nlines": {p: nlines[p] for p in sorted(needed)},
        "terms": terms,
        "reruns": reruns,
        "seconds": round(time.monotonic() - t0, 1),
    }


def _child(task, archive, info, out_path):
    rec = task_record(task, archive, info)
    with gzip.open(out_path, "at", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def done_tasks(out: Path) -> set:
    if not out.exists():
        return set()
    got = set()
    try:
        with gzip.open(out, "rt", encoding="utf-8") as f:
            for line in f:
                if line.endswith("\n"):
                    got.add(json.loads(line)["task_id"])
    except (EOFError, OSError):  # a write cut short: keep what was read
        pass
    return got


def load_tasks(path: Path) -> dict:
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                t = json.loads(line)
                out[t["id"]] = t
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--prefixes", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args(argv)
    files = episode_files(args.results, args.prefixes.split(","), [int(x) for x in args.seeds.split(",")])
    info = prescan(files)
    tasks = load_tasks(args.pack / "eval.jsonl")
    manifest = {}
    with open(args.pack / "manifest.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                m = json.loads(line)
                manifest[m["task_id"]] = m["file"]
    done = done_tasks(args.out)
    todo = [t for t in sorted(info) if t not in done]
    if args.limit is not None:
        todo = todo[: args.limit]
    n_ops = sum(len(info[t]["ops"]) for t in todo)
    print(f"{len(todo)} tasks to scan ({len(done)} done), {n_ops} cut operations to rerun", file=sys.stderr, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("fork")
    t0 = time.monotonic()
    for i, tid in enumerate(todo):
        p = ctx.Process(target=_child, args=(tasks[tid], args.pack / manifest[tid], info[tid], args.out))
        p.start()
        p.join(args.timeout)
        status = "ok"
        if p.is_alive():
            p.kill()
            p.join()
            status = "timeout: retried without reruns"
            q = ctx.Process(
                target=_child, args=(tasks[tid], args.pack / manifest[tid], dict(info[tid], ops={}), args.out)
            )
            q.start()
            q.join(args.timeout)
            if q.is_alive():
                q.kill()
                q.join()
                status = "timeout"
        elif p.exitcode:
            status = f"exit {p.exitcode}"
        print(f"{i + 1}/{len(todo)} {tid} {status} {time.monotonic() - t0:.0f}s", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
