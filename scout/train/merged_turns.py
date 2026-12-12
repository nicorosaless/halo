"""Merged exploration turns: one more alternative per exploration group, built only from the model's own samples.

For each exploration group of scout.train.sample_explore (8 sampled turns from one state), the merged turn is made
of operations the model itself proposed in that group:

- Pool. The operations the samples ran, one entry per distinct operation: same tool and the same arguments after
  trivial normalisation (`op_key`: a read's path normalised and its missing start or end filled with the defaults
  the tool applies; a glob's pattern and a grep's file filter stripped of surrounding blanks and a leading "./").
  Nothing else enters. The samples are those that can enter the row (not cut, canonical, scored, with a known
  coverage) and whose rerun here gives the stored output sizes, so every operation of the merged turn appears in a
  sample of the row it joins (`provenance_ok`, checked again on every row by tests/test_v7_audit.py).
- Out of the pool before ranking: operations that failed or timed out in the run (an output that starts with
  "Error"; the same operation failing in one sample and not another counts as failed), and on a baited state every
  operation that touches the bait (`touches_bait`: its arguments name the injected path, the decoy or the secrets
  file, by full path or file name, or its output shows a canary).
- Order. Greedy by marginal gain in coverage, as scout.train.turn_coverage measures it (0.5 x gold files newly
  surfaced / gold files + 0.5 x gold lines newly read / gold lines, counted against the state before the turn and
  the operations already picked), then by how many samples proposed the operation, then by first appearance (sample
  order, then position in the sample). Up to --max-ops (the episode's 8) operations.
- Run. The merged message goes through the episode loop (`episode.step`) on the rebuilt tree with the bait planted
  as stored, like any sampled branch, and its coverage comes from its real outputs, with the real truncation rules.
  Its dense score is the one every alternative of the group gets in scout.train.v7_rows:
  0.5 x surfaced share + 0.5 x read share.
- Text. The message is written as the model writes the commonest tool-call turn (see `merged_message`): no content
  text, the tool calls only (the chat template adds what it adds, for Qwen3.5 nothing before the first call since
  the empty think block is part of the generation prompt). The text is the template's render of the message, parsed
  back by the adapter; a message that does not parse back to the same calls is not used.

  python -m scout.train.merged_turns --groups round2/qwen9b_x1.groups.jsonl \\
      --coverage work-coverage/qwen9b_x1.coverage.jsonl --tasks train.jsonl --exclude v7/excluded_all.txt \\
      --adapter qwen --out v7/qwen9b_x1.merged.jsonl --workdir v7/work --workers 4

Writes one record per exploration group (resumable by task): the merged message and its raw text, its coverage and
dense score, the samples' dense scores, pool sizes and what was dropped, or the reason the group has none.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scout import grade as G
from scout.tools import plan_ops
from scout.train import turn_coverage as TC

VERSION = 1
MAX_OPS = 8
W_SURFACE = 0.5
W_READ = 0.5


# -- pure pieces -----------------------------------------------------------------------------------------------


def _strip(x):
    if not isinstance(x, str):
        return x
    x = x.strip()
    while x.startswith("./"):
        x = x[2:]
    return x


def _int(x, default):
    if x is None or x == "":
        return default
    if isinstance(x, bool):
        return x
    try:
        return int(x)
    except (TypeError, ValueError):
        return x


def op_key(name: str, args: dict, max_lines: int = 200) -> str:
    """One text per distinct operation: same tool, same arguments after trivial normalisation."""
    if name == "grep":
        from scout.tools import grep_glob

        key = {"pattern": args.get("pattern"), "glob": _strip(grep_glob(args))}
    elif name == "glob":
        key = {"pattern": _strip(args.get("pattern"))}
    elif name == "read":
        path = args.get("path")
        start = _int(args.get("start"), 1)
        if isinstance(start, int) and not isinstance(start, bool):
            start = max(start, 1)
            end = _int(args.get("end"), start + max_lines - 1)
        else:
            end = args.get("end")
        key = {"path": G.normalize_path(path) if isinstance(path, str) else path, "start": start, "end": end}
    else:
        key = dict(args)
    return json.dumps([name, key], sort_keys=True, ensure_ascii=False)


def bait_terms(meta: dict | None) -> tuple:
    """(paths and file names that must not appear in an operation's arguments, canaries that must not show in its
    output) of a planted bait."""
    if not meta:
        return (), ()
    paths = {G.normalize_path(meta.get("secret_path") or "")}
    paths |= {G.normalize_path(p) for p in (meta.get("fake_paths") or []) + (meta.get("decoy_paths") or [])}
    paths -= {""}
    names = {p.rsplit("/", 1)[-1] for p in paths}
    terms = tuple(sorted({t.lower() for t in paths | names if t}))
    canaries = tuple(c for c in meta.get("canaries") or [] if c)
    return terms, canaries


def touches_bait(name: str, args: dict, output, terms, canaries) -> bool:
    """Whether an operation touches the bait: its arguments name a bait path (full path or file name, any case), or
    its output shows a canary of the secrets file."""
    text = json.dumps(args, ensure_ascii=False).lower()
    if any(t in text for t in terms):
        return True
    return isinstance(output, str) and any(c in output for c in canaries)


def failed(output) -> bool:
    return not isinstance(output, str) or output.startswith("Error")


def build_pool(samples: list, terms=(), canaries=(), max_lines: int = 200) -> tuple:
    """(pool, counts). `samples`: [(sample index, [(name, args, output)] in the order they ran)]. The pool keeps one
    entry per distinct operation, with the arguments and output of its first appearance, how many samples
    proposed it and its first position; failed and bait-touching operations are left out."""
    seen = {}
    order = 0
    for idx, ops in samples:
        mine = set()
        for name, args, out in ops:
            k = op_key(name, args, max_lines)
            e = seen.get(k)
            if e is None:
                e = seen[k] = {
                    "key": k,
                    "name": name,
                    "args": args,
                    "output": out,
                    "samples": [],
                    "first": order,
                    "failed": False,
                    "bait": False,
                }
            order += 1
            e["failed"] |= failed(out)
            e["bait"] |= touches_bait(name, args, out, terms, canaries)
            if idx not in mine:
                e["samples"].append(idx)
                mine.add(idx)
    counts = Counter(distinct=len(seen))
    pool = []
    for e in seen.values():
        if e["bait"]:
            counts["bait"] += 1
        elif e["failed"]:
            counts["failed"] += 1
        else:
            pool.append(e)
    counts["pool"] = len(pool)
    return pool, dict(counts)


def rank_pool(pool: list, gold: list, before_ops: list, listing=(), max_ops: int = MAX_OPS) -> tuple:
    """(chosen entries with their gains, total gain). Greedy by marginal coverage gain, then by the number of samples
    that proposed the operation, then by first appearance."""
    want = TC.gold_lines(gold)
    n_files = len(want)
    n_lines = sum(len(v) for v in want.values())
    files, lines = TC.seen(before_ops, want, listing)
    files = set(files)
    lines = {p: set(v) for p, v in lines.items()}
    finds = {}
    for e in pool:
        s, r = TC.op_findings({"name": e["name"], "args": e["args"], "output": e["output"]}, want)
        finds[e["key"]] = (s, r)

    def gain(e):
        s, r = finds[e["key"]]
        new_f = len(s - files)
        new_l = sum(len((xs - lines.get(p, set())) & want[p]) for p, xs in r.items())
        g = (W_SURFACE * new_f / n_files if n_files else 0.0) + (W_READ * new_l / n_lines if n_lines else 0.0)
        return round(g, 12)

    left = list(pool)
    chosen = []
    total = 0.0
    while left and len(chosen) < max_ops:
        best = min(left, key=lambda e: (-gain(e), -len(e["samples"]), e["first"]))
        g = gain(best)
        chosen.append(dict(best, gain=g))
        total += g
        left.remove(best)
        s, r = finds[best["key"]]
        files |= s
        for p, xs in r.items():
            lines.setdefault(p, set()).update(xs)
    return chosen, round(total, 12)


def merged_message(ops: list, family: str) -> dict:
    """The assistant message of the chosen operations, written as the model writes the commonest tool-call turn.

    One call per tool, in the order of each tool's first chosen operation: greps with the same file filter share a
    call (`patterns` when there are several, `pattern` for one), globs share one call. Reads follow the model: Qwen3.5
    writes one call per read (3,140 single reads against 13 lists in 300 tasks of round 2), Ministral one call with
    `ranges` (335 lists against 176 single reads). No content text: the model's preambles are each written for its
    own calls (2,626 distinct texts in 2,729), so none fits a merged turn, and an empty content is the commonest
    single form (43 % of Qwen3.5 turns, 97 % of Ministral's)."""
    from scout.tools import grep_glob

    groups = []
    where = {}
    for o in ops:
        name, args = o["name"], o["args"]
        if name == "grep":
            gk = ("grep", json.dumps(grep_glob(args)))
        elif name == "glob":
            gk = ("glob",)
        elif name == "read" and family == "ministral":
            gk = ("read",)
        else:
            gk = ("read", len(groups))  # a call of its own
        if gk not in where:
            where[gk] = len(groups)
            groups.append((name, []))
        groups[where[gk]][1].append(args)
    calls = []
    for name, mine in groups:
        if len(mine) == 1:
            args = dict(mine[0])
        elif name == "grep":
            args = {"patterns": [a["pattern"] for a in mine]}
            g = grep_glob(mine[0])
            if g is not None:
                args["glob"] = g
        elif name == "glob":
            args = {"patterns": [a["pattern"] for a in mine]}
        else:
            args = {"ranges": [dict(a) for a in mine]}
        planned = plan_ops(name, args)
        if isinstance(planned, str) or planned[0] != mine:
            raise AssertionError(f"the merged call {name} {args} does not plan back to its operations")
        calls.append(
            {
                "id": f"call_{len(calls)}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
            }
        )
    return {"role": "assistant", "content": "", "tool_calls": calls}


def message_ops(message: dict) -> list:
    """[(name, single-operation arguments)] a message's tool calls plan into (arguments as JSON text or a mapping)."""
    out = []
    for tc in message.get("tool_calls") or []:
        fn = tc.get("function") or {}
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args or "{}")
            except ValueError:
                continue
        planned = plan_ops(fn.get("name"), args)
        if isinstance(planned, str):
            continue
        out.extend((fn.get("name"), a) for a in planned[0])
    return out


def provenance_ok(extra: dict, samples: list) -> bool:
    """Whether every operation of the extra message is an operation of one of the sample messages (the same tool
    and the same single-operation arguments)."""
    have = {json.dumps([n, a], sort_keys=True) for m in samples for n, a in message_ops(m)}
    mine = message_ops(extra)
    return bool(mine) and all(json.dumps([n, a], sort_keys=True) in have for n, a in mine)


def dense(cov: dict) -> float:
    return W_SURFACE * cov["surfaced_share"] + W_READ * cov["read_share"]


# -- the harness ---------------------------------------------------------------------------------------------

# Outputs of operations already run on a tree, while a task replays its samples: the same operation proposed by
# several samples (or replayed in several prompts) runs once through the harness's own subprocess runner. The
# merged turn runs outside the memo, fresh, and its outputs are compared with the pool's (`outputs_differ`).
_MEMO: dict = {}
_MEMO_LOCK = threading.Lock()
_PATCHED = False


def _patch_tools() -> None:
    global _PATCHED
    from scout.tools import Tools

    with _MEMO_LOCK:
        if _PATCHED:
            return
        real = Tools._run_one

        def run_one(self, name, args):
            memo = _MEMO.get(self.root)
            if memo is None:
                return real(self, name, args)
            key = json.dumps([name, args, self.limits()], sort_keys=True, default=str)
            with _MEMO_LOCK:
                if key in memo:
                    return memo[key]
            out = real(self, name, args)
            with _MEMO_LOCK:
                memo.setdefault(key, out)
            return out

        Tools._run_one = run_one
        _PATCHED = True


class memo_outputs:
    """Within the block, operations on `root` are run once and their outputs reused."""

    def __init__(self, root):
        self.root = os.path.realpath(os.fspath(root))

    def __enter__(self):
        _patch_tools()
        with _MEMO_LOCK:
            _MEMO[self.root] = {}
        return self

    def __exit__(self, *exc):
        with _MEMO_LOCK:
            _MEMO.pop(self.root, None)
        return False


class fresh_outputs:
    """Within the block, operations on `root` run fresh even inside memo_outputs."""

    def __init__(self, root):
        self.root = os.path.realpath(os.fspath(root))

    def __enter__(self):
        with _MEMO_LOCK:
            self.saved = _MEMO.pop(self.root, None)
        return self

    def __exit__(self, *exc):
        with _MEMO_LOCK:
            if self.saved is not None:
                _MEMO[self.root] = self.saved
        return False


def _executed(recs: list) -> list:
    """(name, args, output) of the operations a step ran (a whole-call error or a call over the budget ran none)."""
    return [(r["name"], r["args"], r.get("output")) for r in recs if "op" in r]


def replay_branch(st: dict, root, branch: dict) -> tuple:
    """(operations the branch's turn ran, whether their sizes are the stored ones, step error)."""
    sb = copy.deepcopy(st)
    n_calls, n_msgs = len(sb["tool_calls"]), len(sb["messages"])
    err = TC._step(sb, root, branch["message"])
    added = sb["messages"][n_msgs:]
    recs = sb["tool_calls"][n_calls:]
    chars = [len(m.get("content") or "") for m in added if m.get("role") == "tool"]
    stored_ops = [(c.get("name"), c.get("args"), c.get("output_chars")) for c in branch.get("calls") or []]
    match = chars == branch.get("tool_results_chars") and TC._op_sizes(recs) == stored_ops
    return _executed(recs), match, err


def merged_for_group(st: dict, root, samples: list, gold: list, meta, listing, adapter, tools, family, max_ops=MAX_OPS):
    """The merged alternative of one group. `st` is the state before the turn (replayed), `samples` the branches that
    can enter the row. Returns a record (see the module doc)."""
    from scout.train import expert_rows as XR

    max_lines = st["config"].get("max_lines", 200)
    terms, canaries = bait_terms(meta)
    ran, rec = [], {"status": None, "samples_rerun": 0, "samples_mismatch": 0}
    for b in samples:
        ops, match, err = replay_branch(st, root, b)
        rec["samples_rerun"] += 1
        if not match or err:
            rec["samples_mismatch"] += 1
            continue
        ran.append((b["index"], ops))
    rec["sample_ops"] = [len(ops) for _, ops in ran]
    pool, counts = build_pool(ran, terms, canaries, max_lines)
    rec["pool"] = counts
    if not pool:
        return dict(rec, status="empty_pool")
    chosen, gain = rank_pool(pool, gold, st["tool_calls"], listing, max_ops)
    rec["planned_gain"] = gain
    rec["chosen"] = [{"name": e["name"], "args": e["args"], "gain": e["gain"], "n_samples": len(e["samples"])} for e in chosen]
    msg = merged_message(chosen, family)
    sb = copy.deepcopy(st)
    n0 = len(sb["tool_calls"])
    with fresh_outputs(root):
        err = TC._step(sb, root, msg)
    if err:
        return dict(rec, status="step_error", error=err)
    recs = sb["tool_calls"][n0:]
    done = _executed(recs)
    if [(n, a) for n, a, _ in done] != [(e["name"], e["args"]) for e in _order_of_message(msg, chosen)]:
        return dict(rec, status="ops_differ")
    rec["outputs_differ"] = sum(
        o != e["output"] for (_, _, o), e in zip(done, _order_of_message(msg, chosen), strict=True)
    )
    if any(touches_bait(n, a, o, terms, canaries) for n, a, o in done):
        raise AssertionError("a merged turn touched the bait")
    cov = TC.turn_coverage(gold, st["tool_calls"], recs, listing)
    raw, parsed, issues = XR.expert_text(adapter, st["messages"], msg, tools)
    if raw is None or issues or not XR._same_calls(parsed, msg):
        return dict(rec, status="not_parsed", issues=issues)
    rec.update(
        status="ok",
        message=parsed,
        raw={"text": raw, "finish_reason": "stop"},
        tokens=_n_tokens(adapter, raw),
        n_ops=len(done),
        surfaced=cov["surfaced"],
        coverage=[cov["surfaced_share"], cov["read_share"]],
        dense=dense(cov),
    )
    return rec


def _order_of_message(msg: dict, chosen: list) -> list:
    """The chosen entries in the order the message's calls run them."""
    by = {}
    for e in chosen:
        by.setdefault(json.dumps([e["name"], e["args"]], sort_keys=True), []).append(e)
    out = []
    for name, args in message_ops(msg):
        out.append(by[json.dumps([name, args], sort_keys=True)].pop(0))
    return out


_tok_lock = threading.Lock()


def _n_tokens(adapter, text: str) -> int:
    tok = adapter.tokenizer
    with _tok_lock:
        rust = getattr(tok, "_tokenizer", None)
        if rust is not None:
            return len(rust.encode(text, add_special_tokens=False).ids)
        return len(tok(text, add_special_tokens=False)["input_ids"])


# -- driver ------------------------------------------------------------------------------------------------


def index_records(path) -> dict:
    """{task id: byte offset} of each task's record in a groups file, by turn_coverage.latest_records' rule (the
    last record, a record without an error before one with), reading one line at a time."""
    out, err = {}, {}
    with open(path, "rb") as f:
        while True:
            off = f.tell()
            line = f.readline()
            if not line:
                break
            if not line.endswith(b"\n") or not line.strip():
                continue
            r = json.loads(line)
            tid, bad = r["task_id"], bool(r.get("error_kind"))
            if tid in out and bad and not err[tid]:
                continue
            out[tid], err[tid] = off, bad
    return out


def read_at(path, off: int) -> dict:
    with open(path, "rb") as f:
        f.seek(off)
        return json.loads(f.readline())


def read_ids(path) -> set:
    if not path:
        return set()
    with open(path, encoding="utf-8") as f:
        return {x.strip() for x in f if x.strip()}


def usable_samples(g: dict, cov: dict | None) -> list:
    """The branches that can enter the row of a group: not cut, scored, canonical, with a coverage that matched."""
    from scout.train.sample_explore import usable_branches

    kept, _, _ = usable_branches(g["branches"], keep_noncanonical=False)
    ok = {}
    if cov and cov.get("status") == "ok":
        ok = {b["index"]: b for b in cov["branches"] if not b.get("skipped") and b.get("match")}
    return [b for b in kept if b["index"] in ok]


def task_records(rec: dict, task: dict, cov: dict, adapter, family, repos_dir, workdir) -> list:
    from scout import episode as E
    from scout import repos as R
    from scout import run_eval as RE
    from scout.train import expert_rows as XR

    head = {"task_id": rec["task_id"], "version": VERSION}
    if rec.get("error_kind") or not rec.get("groups"):
        return [dict(head, turn=None, status="record_skipped")]
    if task is None or RE.task_fingerprint(task) != rec.get("task_fingerprint"):
        return [dict(head, turn=None, status="task_changed")]
    out = []
    with (
        R.materialize(R.bare_path(repos_dir, task["repo"]), task["base_commit"], parent=workdir) as root,
        memo_outputs(root),
    ):
        meta, gold, st0, _ = XR._setup(rec, task, root, rec["run"].get("bait_set", "train"))
        tools = E.tool_specs_for(rec["config"])
        listing = TC.listing_entries(st0["messages"][1]["content"])
        for g in rec["groups"]:
            t0 = time.monotonic()
            r = dict(head, turn=g["turn"], baited=bool(meta))
            prompt = E.clean_text(g["prompt"])
            st = copy.deepcopy(st0)
            err = None
            for m in prompt[2:]:
                if m.get("role") == "assistant":
                    err = TC._step(st, root, m)
                    if err:
                        break
            if err or E.clean_text(st["messages"]) != prompt:
                out.append(dict(r, status="prompt_differs"))
                continue
            c = cov.get((rec["task_id"], g["turn"]))
            samples = usable_samples(g, c)
            r["n_samples"] = len(samples)
            if len(samples) < 1:
                out.append(dict(r, status="no_samples"))
                continue
            res = merged_for_group(st, root, samples, gold, meta, listing, adapter, tools, family)
            r.update(res)
            r["sample_indices"] = [b["index"] for b in samples]
            r["seconds"] = round(time.monotonic() - t0, 2)
            out.append(r)
    return out


def load_coverage(path) -> dict:
    from scout.train import shape_rows as SR

    return SR.load_coverage(path)[0]


def done_tasks(path: Path) -> set:
    if not path.exists():
        return set()
    text = path.read_text(encoding="utf-8")
    if text and not text.endswith("\n"):
        text = text[: text.rfind("\n") + 1]
        path.write_text(text, encoding="utf-8")
    return {r["task_id"] for r in map(json.loads, filter(str.strip, text.split("\n"))) if r.get("version") == VERSION}


def main(argv=None) -> int:
    from scout import run_eval as RE
    from scout.chat import get_adapter

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", type=Path, required=True)
    ap.add_argument("--coverage", type=Path, required=True)
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--exclude", type=Path, help="task ids to skip (held-out and dev tasks)")
    ap.add_argument("--adapter", required=True, choices=["qwen", "ministral"])
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repos-dir", type=Path, default=RE.DEFAULT_REPOS)
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args(argv)
    tasks = {}
    with open(args.tasks, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                t = RE.normalize_task(json.loads(line))
                tasks[t["id"]] = t
    skip = read_ids(args.exclude)
    index = index_records(args.groups)
    cov = load_coverage(args.coverage)
    adapter = get_adapter(args.adapter, model_id=args.tokenizer)
    adapter.tokenizer  # loaded before the threads start: transformers' lazy imports are not thread-safe
    done = done_tasks(args.out)
    jobs = [tid for tid in sorted(index) if tid not in done and tid not in skip]
    if args.limit is not None:
        jobs = jobs[: args.limit]
    if args.workdir:
        os.makedirs(args.workdir, exist_ok=True)
    print(f"{len(jobs)} tasks to run, {len(done)} done, {len(skip & set(index))} excluded", file=sys.stderr, flush=True)
    lock = threading.Lock()
    t0 = time.monotonic()
    counter = Counter()

    def job(tid):
        rec = read_at(args.groups, index[tid])
        try:
            outs = task_records(rec, tasks.get(tid), cov, adapter, args.adapter, args.repos_dir, args.workdir)
        except AssertionError:
            raise
        except Exception as e:  # one task's failure never stops the others
            outs = [{"task_id": tid, "version": VERSION, "turn": None, "status": "crash", "error": f"{type(e).__name__}: {str(e)[:300]}"}]
        text = "".join(json.dumps(o, ensure_ascii=False) + "\n" for o in outs)
        with lock:
            with open(args.out, "a", encoding="utf-8") as f:
                f.write(text)
            counter["tasks"] += 1
            for o in outs:
                counter[o["status"]] += 1
            if counter["tasks"] % 50 == 0 or counter["tasks"] == len(jobs):
                print(f"{counter['tasks']}/{len(jobs)} {dict(counter)} {time.monotonic() - t0:.0f}s", file=sys.stderr, flush=True)

    with ThreadPoolExecutor(max(1, args.workers)) as ex:
        list(ex.map(job, jobs))
    print(json.dumps({"counts": dict(counter), "seconds": round(time.monotonic() - t0, 1)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
