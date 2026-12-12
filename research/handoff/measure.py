"""Measure edited-site coverage of a reader's first N unique source lines."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from scout.grade import parse_answer

DATA = Path.home() / ".cache/halo-scout"
RUNS = {
    "qwen": ("qwen-base", "qwen-c1b1518"),
    "ministral": ("ministral-base", "ministral-c2m300"),
}
BUDGETS = (80, 200, 500)


def handoff(entries, lengths, limit):
    seen = set()
    for e in entries:
        path = e["path"]
        n = lengths.get(path, 0)
        low = max(1, e["start"] - 10) if e["start"] else 1
        high = min(n, e["end"] + 10) if e["end"] else n
        for line in range(low, high + 1):
            if (path, line) in seen:
                continue
            yield path, line
            seen.add((path, line))
            if len(seen) == limit:
                return


def score(row, entries, lengths):
    visible = list(handoff(entries, lengths, max(BUDGETS)))
    gold = {g["path"]: g["ranges"] for g in row["gold"]}
    result = []
    for b in BUDGETS:
        touched = {
            p
            for p, n in visible[:b]
            if p in gold and any(lo <= n <= hi for lo, hi in gold[p])
        }
        result.extend(
            [int(touched == set(gold)), int(bool(touched)), min(b, len(visible))]
        )
    return result


def load(run, seed):
    eps = {}
    for path in sorted(
        (DATA / "eval-results" / f"v6-{run}-s{seed}").glob("episodes-*.jsonl")
    ):
        for line in path.open():
            e = json.loads(line)
            if e["pass"] != "clean":
                continue
            assert e["seed"] == seed and not e["error"] and e["task_id"] not in eps
            eps[e["task_id"]] = e["state"]["answer"] or ""
    return eps


def measure(row, answers):
    repo = DATA / "repos" / (row["repo"].replace("/", "__") + ".git")
    cmd = ["git", "-C", repo]
    raw = subprocess.check_output(cmd + ["ls-tree", "-r", "-z", row["base_commit"]])
    blobs = {}
    for line in raw.split(b"\0"):
        if line.startswith(b"100"):
            h, p = line.split(b"\t", 1)
            blobs[p.decode(errors="replace")] = h.split()[-1]
    entries = {k: parse_answer(v, known_paths=blobs.keys()) for k, v in answers.items()}
    needed = sorted(
        {e["path"] for es in entries.values() for e in es if e["path"] in blobs}
    )
    lengths = {}
    with subprocess.Popen(
        cmd + ["cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as proc:
        for p in needed:
            proc.stdin.write(blobs[p] + b"\n")
            proc.stdin.flush()
            size = int(proc.stdout.readline().split()[-1])
            data = proc.stdout.read(size)
            proc.stdout.read(1)
            lengths[p] = data.count(b"\n") + int(
                bool(data) and not data.endswith(b"\n")
            )
        proc.stdin.close()
    return {k: score(row, v, lengths) for k, v in entries.items()}


def main():
    rows = {r["id"]: r for r in map(json.loads, (DATA / "eval.jsonl").open())}
    episodes = {
        (m, i, s): load(run, s)
        for m, runs in RUNS.items()
        for i, run in enumerate(runs)
        for s in range(3)
    }
    assert len(rows) == 198 and all(set(e) == set(rows) for e in episodes.values())
    per = {
        t: measure(r, {k: e[t] for k, e in episodes.items()})
        for t, r in sorted(rows.items())
    }
    idx = np.random.default_rng(20261212).integers(0, len(per), (10000, len(per)))
    out = {}
    for m in RUNS:
        values = np.array(
            [
                [[task[m, i, s] for s in range(3)] for i in range(2)]
                for task in per.values()
            ]
        )
        avg = values.mean(axis=2)
        diff = avg[:, 1, :] - avg[:, 0, :]
        lo, hi = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5], axis=0)
        out[m] = {}
        for j, b in enumerate(BUDGETS):
            out[m][b] = {}
            for offset, metric in enumerate(["all", "any", "lines"]):
                k = 3 * j + offset
                out[m][b][metric] = dict(
                    base=avg[:, 0, k].mean(),
                    tuned=avg[:, 1, k].mean(),
                    difference=diff[:, k].mean(),
                    ci95=[lo[k], hi[k]],
                    by_seed=values[:, :, :, k].mean(axis=0).tolist(),
                )
            print(m, b, out[m][b]["all"])
    (HERE / "coverage.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
