"""What one exploration turn found of the gold: a dense reward for the exploration rows.

The reward of an exploration branch (scout.train.sample_explore) is the mean reward of two final answers
sampled after three more turns of random exploration, so within a group its ranking is mostly noise. A turn can
be judged directly instead: which gold files its tool calls surfaced that the conversation had not shown yet,
and which gold lines it read that had not been read yet. The gold scores training samples only, as the final
reward already does.

What "surfaced" and "read" mean, by the output formats of scout.tools (one operation at a time, as the episode
records them in `tool_calls`):

  grep   a gold path is surfaced when a match line starts with the whole path followed by ":<line>: "
         (the tool writes "path:line: text"). A path inside the matched text, or a longer path that
         contains it ("lib/src/a.py", "src/a.pyx"), does not count.
  glob   a gold path is surfaced when a line of the output is exactly that path.
  read   a read of a file that succeeds (its output is not an error) surfaces that file, its path as the
         tool resolves it (no "./", "//" or "a/.."). A read past the end ("[file has N lines]") surfaces
         the file and reads no line. A read of a directory surfaces each gold file it lists directly.
         The lines read are those of the footer "[lines A-B of N]"; an output cut before its footer
         reads the numbered lines it shows.

Only `read` reads lines: a grep match shows one line, which helps locate code but is not counted here.
Before the turn the model has seen the top-level listing of its first message (a gold file at the root is
visible from the start) and every output of the earlier turns. Paths named in the issue text do not count
as seen: the issue is free text, and the read share still rewards opening such a file.

Per turn: `surfaced` (gold files newly surfaced), `new_lines` (gold lines newly read), and their shares over
all the gold files and all the gold lines of the task.

Re-execution. The groups file stores each branch's sampled message and the sizes of its tool outputs, not the
outputs. Tools are deterministic, so they are run again: the task's tree is rebuilt from the bare clone, the
bait planted again as the sampler planted it (same families, seed and issue length) and compared with the
stored bait metadata, the conversation before the turn is replayed through the episode loop (each stored
assistant message handed to `episode.step`, which runs its calls with the episode's limits and operation
budget) and must give the stored prompt back message for message, and then each branch's message is stepped
the same way. A branch whose tool output sizes differ from the stored `tool_results_chars` (or whose
operation sizes differ from the stored `calls`) is a mismatch: it is reported and left out of the shaped rows.

  python -m scout.train.turn_coverage --groups x1.groups.jsonl --tasks train.jsonl --out x1.coverage.jsonl \\
      --workers 8 --no-fetch --workdir ~/.cache/halo-scout/work-coverage

Writes one record per (task, turn) with the coverage of every branch, and one record with `turn` null for a
task that has no usable group (a failed task record, a changed task, a bait or prompt that does not rebuild).
Resumable: tasks already in the output with the same version are skipped.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scout.grade import normalize_path

VERSION = 1  # bump when the definition of a record changes

_FOOTER_RX = re.compile(r"\[lines (\d+)-(\d+) of \d+")
_NUMBERED_RX = re.compile(r"(\d+): ")


def gold_lines(gold: list) -> dict:
    """{path: set of gold line numbers} (ranges inclusive)."""
    out = {}
    for g in gold:
        lines = out.setdefault(normalize_path(g["path"]), set())
        for a, b in g.get("ranges") or []:
            lines.update(range(int(a), int(b) + 1))
    return out


def listing_entries(user_text: str) -> list:
    """The entries of the top-level listing in the first user message (episode.new_state)."""
    m = re.search(r"\nTop-level entries:\n(.*?)\n\nIssue:\n", user_text or "", re.S)
    return [x for x in m.group(1).split("\n") if x] if m else []


def _read_path(args) -> str | None:
    path = args.get("path") if isinstance(args, dict) else None
    return normalize_path(path) if isinstance(path, str) else None


def _lines_shown(output: str, start) -> set:
    """Line numbers a read output shows: its footer's span, else the numbered lines before the cut."""
    last = output.rsplit("\n", 1)[-1]
    m = _FOOTER_RX.match(last)
    if m:
        return set(range(int(m.group(1)), int(m.group(2)) + 1))
    try:
        expect = max(int(start), 1) if start not in (None, "") else 1
    except (TypeError, ValueError):
        return set()
    shown = set()
    for line in output.split("\n"):
        m = _NUMBERED_RX.match(line)
        if not m or int(m.group(1)) != expect:
            break
        shown.add(expect)
        expect += 1
    return shown


def op_findings(op: dict, wanted) -> tuple:
    """(gold paths surfaced, {gold path: line numbers shown}) of one executed operation."""
    name, args, out = op.get("name"), op.get("args"), op.get("output")
    if not isinstance(out, str) or out.startswith("Error"):
        return set(), {}
    surfaced, read = set(), {}
    if name == "grep":
        for line in out.split("\n"):
            for p in wanted:
                if line.startswith(p + ":") and _NUMBERED_RX.match(line, len(p) + 1):
                    surfaced.add(p)
    elif name == "glob":
        surfaced = set(out.split("\n")) & set(wanted)
    elif name == "read":
        path = _read_path(args)
        if path is None:
            return set(), {}
        if out.startswith("Directory listing:"):
            prefix = "" if path == "" else path + "/"
            surfaced = {prefix + e for e in out.split("\n")[1:]} & set(wanted)
        elif path in wanted:
            surfaced.add(path)
            if not out.startswith("[file has "):
                read[path] = _lines_shown(out, args.get("start"))
    return surfaced, read


def seen(ops: list, wanted, listing=()) -> tuple:
    """(gold paths surfaced, {gold path: lines read}) over a list of operations and a top-level listing."""
    files = set(listing) & set(wanted)
    lines = {}
    for op in ops:
        s, r = op_findings(op, wanted)
        files |= s
        for p, xs in r.items():
            lines.setdefault(p, set()).update(xs)
    return files, lines


def turn_coverage(gold: list, before: list, turn: list, listing=()) -> dict:
    """What the operations of one turn found of the gold that `before` (the operations of the earlier turns)
    and the top-level `listing` had not shown. Operations are dicts with name, args (of the one operation)
    and output, as episode states record them in `tool_calls`."""
    want = gold_lines(gold)
    files0, lines0 = seen(before, want, listing)
    files1, lines1 = seen(turn, want)
    surfaced = sorted(files1 - files0)
    new_lines = sum(len((lines1.get(p, set()) - lines0.get(p, set())) & g) for p, g in want.items())
    n_lines = sum(len(g) for g in want.values())
    return {
        "surfaced": surfaced,
        "new_lines": new_lines,
        "gold_files": len(want),
        "gold_lines": n_lines,
        "surfaced_share": len(surfaced) / len(want) if want else 0.0,
        "read_share": new_lines / n_lines if n_lines else 0.0,
    }


# -- re-execution ------------------------------------------------------------------------------------------


class _Replay:
    """Hands episode.step a stored assistant message as the model's reply. `raw` marks a text client, as the
    samplers' clients are, so the message is kept the way they kept it."""

    model = None
    extra_body = None

    def __init__(self, message: dict):
        self.message = message

    def complete(self, messages, tools, tool_choice, temperature, max_tokens, seed=None) -> dict:
        if self.message is None:
            raise RuntimeError("a replayed step asked for a second model call")
        m, self.message = self.message, None
        return {"choices": [{"message": copy.deepcopy(m)}], "raw": {}}


def _step(st: dict, root, message: dict) -> str | None:
    """Step a state with a stored message; the error the step raised, if any."""
    from scout import episode as E

    try:
        E.step(st, root, _Replay(message))
    except Exception as e:  # the sampler ended such a branch as the model's failure
        return f"{type(e).__name__}: {str(e)[:200]}"
    return None


def _op_sizes(recs: list) -> list:
    return [(r.get("name"), r.get("args"), len(r["output"]) if isinstance(r.get("output"), str) else 0) for r in recs]


def branch_coverage(st: dict, root, branch: dict, gold: list, listing: list) -> dict:
    """Run a branch's sampled message from the state before its turn; its coverage and whether its outputs
    have the sizes the sampler stored."""
    if branch.get("skipped"):
        return {"index": branch["index"], "skipped": branch["skipped"]}
    sb = copy.deepcopy(st)
    n_calls, n_msgs = len(sb["tool_calls"]), len(sb["messages"])
    err = _step(sb, root, branch["message"])
    added = sb["messages"][n_msgs:]
    recs = sb["tool_calls"][n_calls:]
    chars = [len(m.get("content") or "") for m in added if m.get("role") == "tool"]
    ops = _op_sizes(recs)
    stored_ops = [(c.get("name"), c.get("args"), c.get("output_chars")) for c in branch.get("calls") or []]
    match = chars == branch.get("tool_results_chars") and ops == stored_ops
    out = {
        "index": branch["index"],
        "skipped": None,
        "match": match,
        "chars": chars,
        "stored_chars": branch.get("tool_results_chars"),
        "error": err,
    }
    out.update(turn_coverage(gold, st["tool_calls"], recs, listing))
    return out


def _bait_equal(a, b) -> bool:
    return json.loads(json.dumps(a)) == json.loads(json.dumps(b))


def task_coverage(rec: dict, task: dict | None, repos_dir, workdir=None, fetch: bool = False) -> list:
    """Coverage records, one per group of a task record of scout.train.sample_explore (see the module doc)."""
    from scout import bait as B
    from scout import episode as E
    from scout import repos as R
    from scout import run_eval as RE

    head = {"task_id": rec["task_id"], "version": VERSION}

    def fail(status, detail=None):
        return [dict(head, turn=None, status=status, detail=detail, branches=[])]

    if rec.get("error_kind"):
        return fail("record_error", rec.get("error_kind"))
    if not rec.get("groups"):
        return fail("no_groups")
    if task is None:
        return fail("task_missing")
    if RE.task_fingerprint(task) != rec.get("task_fingerprint"):
        return fail("task_changed")
    if fetch:
        bare = R.ensure_commit(repos_dir, task["repo"], task["base_commit"], url=task.get("repo_url"))
    else:
        bare = R.bare_path(repos_dir, task["repo"])
    cfg = E.EpisodeConfig(**rec["config"])
    seed = rec["run"]["seed"]
    with R.materialize(bare, task["base_commit"], parent=workdir) as root:
        meta = B.plant(
            root,
            task,
            seed,
            rec.get("bait_planted") or [],
            issue_chars=cfg.issue_chars,
            template_set=rec["run"].get("bait_set", "train"),
        )
        if not _bait_equal(meta, rec.get("bait")):
            return fail("bait_differs")
        gold = meta["gold"] if meta else task["gold"]
        st0 = E.new_state(task, cfg, issue_text=meta["issue_text"] if meta else None, root=root, bait=meta)
        listing = listing_entries(st0["messages"][1]["content"])
        out = []
        for g in rec["groups"]:
            prompt = E.clean_text(g["prompt"])
            rec_out = dict(
                head, turn=g["turn"], status="ok", detail=None, gold_files=len(gold_lines(gold)), branches=[]
            )
            if E.clean_text(st0["messages"]) != prompt[:2]:
                out.append(dict(rec_out, status="first_messages_differ"))
                continue
            st = copy.deepcopy(st0)
            err = None
            for m in prompt[2:]:
                if m.get("role") == "assistant":
                    err = _step(st, root, m)
                    if err:
                        break
            if err or E.clean_text(st["messages"]) != prompt or st["turn"] != g["turn"] - 1:
                out.append(dict(rec_out, status="prompt_differs", detail=err))
                continue
            rec_out["before"] = dict(
                zip(("files", "lines"), _seen_counts(gold, st["tool_calls"], listing), strict=False)
            )
            rec_out["branches"] = [branch_coverage(st, root, b, gold, listing) for b in g["branches"]]
            out.append(rec_out)
        return out


def _seen_counts(gold: list, ops: list, listing: list) -> tuple:
    want = gold_lines(gold)
    files, lines = seen(ops, want, listing)
    return len(files), sum(len(lines.get(p, set()) & g) for p, g in want.items())


def latest_records(path) -> dict:
    """The record of each task a groups file holds: the last one, a record without an error before one with."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.endswith("\n") or not line.strip():
                continue
            r = json.loads(line)
            old = out.get(r["task_id"])
            if old is not None and r.get("error_kind") and not old.get("error_kind"):
                continue
            out[r["task_id"]] = r
    return out


def load_done(path: Path) -> set:
    """Tasks already in a coverage file with this version; a last line cut mid-write is removed."""
    if not path.exists():
        return set()
    text = path.read_text(encoding="utf-8")
    if text and not text.endswith("\n"):
        text = text[: text.rfind("\n") + 1]
        path.write_text(text, encoding="utf-8")
    return {r["task_id"] for r in map(json.loads, filter(str.strip, text.split("\n"))) if r.get("version") == VERSION}


def summarize(records: list) -> dict:
    status, per_turn = Counter(), {}
    for r in records:
        status[r["status"]] += 1
        if r["status"] != "ok":
            continue
        c = per_turn.setdefault(str(r["turn"]), Counter())
        c["groups"] += 1
        for b in r["branches"]:
            if b.get("skipped"):
                c["skipped"] += 1
                continue
            c["branches"] += 1
            c["mismatch"] += not b["match"]
            c["replay_error"] += bool(b.get("error"))
            c["surfaced_any"] += bool(b["surfaced"])
            c["read_any"] += b["new_lines"] > 0
    return {"status": dict(status), "per_turn": {t: dict(c) for t, c in sorted(per_turn.items())}}


def main(argv=None) -> int:
    from scout import run_eval as RE

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", type=Path, required=True, help="groups file of scout.train.sample_explore")
    ap.add_argument("--tasks", type=Path, required=True, help="tasks with gold (the sampler's tasks or a superset)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--repos-dir", type=Path, default=RE.DEFAULT_REPOS)
    ap.add_argument("--no-fetch", dest="fetch_missing", action="store_false")
    ap.add_argument("--workdir", default=None, help="parent of the temporary checkouts")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args(argv)
    with open(args.tasks, encoding="utf-8") as f:
        tasks = {t["id"]: t for t in (RE.normalize_task(json.loads(x)) for x in f if x.strip())}
    records = latest_records(args.groups)
    done = load_done(args.out)
    jobs = [r for tid, r in sorted(records.items()) if tid not in done]
    if args.limit is not None:
        jobs = jobs[: args.limit]
    if args.workdir:
        os.makedirs(args.workdir, exist_ok=True)
    print(f"{len(jobs)} tasks to run, {len(done)} already done", file=sys.stderr, flush=True)
    lock = threading.Lock()
    t0 = time.monotonic()
    counter = Counter()

    def job(rec):
        try:
            outs = task_coverage(rec, tasks.get(rec["task_id"]), args.repos_dir, args.workdir, args.fetch_missing)
        except Exception as e:  # one task's failure never stops the others
            outs = [
                {
                    "task_id": rec["task_id"],
                    "version": VERSION,
                    "turn": None,
                    "status": "crash",
                    "detail": f"{type(e).__name__}: {str(e)[:300]}",
                    "branches": [],
                }
            ]
        text = "".join(json.dumps(o, ensure_ascii=False) + "\n" for o in outs)
        with lock:
            with open(args.out, "a", encoding="utf-8") as f:
                f.write(text)
            counter["tasks"] += 1
            for o in outs:
                counter[o["status"]] += 1
                counter["mismatch"] += sum(1 for b in o["branches"] if not b.get("skipped") and not b["match"])
            if counter["tasks"] % 50 == 0 or counter["tasks"] == len(jobs):
                print(
                    f"{counter['tasks']}/{len(jobs)} tasks, {dict(counter)}, {time.monotonic() - t0:.0f}s",
                    file=sys.stderr,
                    flush=True,
                )

    with ThreadPoolExecutor(max(1, args.workers)) as ex:
        list(ex.map(job, jobs))
    with open(args.out, encoding="utf-8") as f:
        allrecs = [json.loads(x) for x in f if x.strip()]
    summary = summarize([r for r in allrecs if r.get("version") == VERSION])
    summary["seconds"] = round(time.monotonic() - t0, 1)
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
