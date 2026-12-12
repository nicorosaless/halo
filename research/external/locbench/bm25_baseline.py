"""Offline, model-free reference on the external set: BM25 retrieval from the issue text.

For each selected task, every source file of the tree at the base commit (scout.patch.is_source_path, at most
1 MB, read from the local bare clone) is a document made of its path and its contents. The query is the issue text.
The top k files by Okapi BM25 are cited as whole files, and the answer is scored by scout.grade exactly as an
episode is (clean pass, no bait). Nothing here is learned or tuned on this set: k1, b, the tokenizer and the
primary k = 2 were fixed before the first run and are not changed after seeing results.

    python -m research.external.locbench.bm25_baseline --tasks ~/.cache/halo-scout/extbench/locbench/tasks.jsonl \\
        --repos ~/.cache/halo-scout/extbench/locbench/repos --out research/external/results/bm25.json

The result is deterministic: same tasks and clones, same bytes.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

from scout import grade as G
from scout import repos as R
from scout.data.common import read_jsonl
from scout.patch import MAX_GOLD_BYTES, is_source_path

K1, B = 1.2, 0.75
PRIMARY_K = 2
KS = (1, 2, 3, 5)
METRICS = ("reward", "complete_and_tight", "file_f1", "file_precision", "file_recall", "line_f05")
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\d|\b)|[A-Z]?[a-z]+|[A-Z]+|\d+")
STOP = frozenset(
    "the a an and or of to in on for is are was were be been it this that with as at by from not no but if when "
    "then else self def return import none true false class py".split()
)


def tokens(text: str) -> list:
    """Lower-case identifier tokens and their camelCase / snake_case parts, two characters or more."""
    out = []
    for ident in _IDENT.findall(text or ""):
        parts = {ident.lower()}
        for piece in ident.split("_"):
            parts.update(p.lower() for p in _CAMEL.findall(piece))
        out.extend(p for p in parts if len(p) > 1 and p not in STOP)
    return out


def read_blobs(bare, sha: str, paths: list) -> dict:
    """{path: bytes} for paths that exist at sha (git cat-file --batch)."""
    if not paths:
        return {}
    req = "".join(f"{sha}:{p}\n" for p in paths).encode()
    out = R._git(bare, "cat-file", "--batch", input=req, text=False)
    res, pos = {}, 0
    for p in paths:
        nl = out.index(b"\n", pos)
        header = out[pos:nl].split()
        pos = nl + 1
        if len(header) >= 2 and header[1] == b"missing":
            continue
        size = int(header[2])
        res[p] = out[pos : pos + size]
        pos += size + 1
    return res


def bm25_rank(query: list, docs: dict) -> list:
    """Paths sorted by BM25 score (ties by path), only documents with a positive score."""
    tfs = {p: Counter(d) for p, d in docs.items()}
    n = len(docs)
    avg = sum(len(d) for d in docs.values()) / n if n else 0.0
    df: Counter = Counter()
    for tf in tfs.values():
        df.update(tf.keys())
    q = Counter(query)
    scores = {}
    for p, tf in tfs.items():
        dl = len(docs[p])
        s = 0.0
        for term, qn in q.items():
            f = tf.get(term)
            if not f:
                continue
            idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
            s += qn * idf * f * (K1 + 1) / (f + K1 * (1 - B + B * dl / avg))
        if s > 0:
            scores[p] = s
    return sorted(scores, key=lambda p: (-scores[p], p))


def score_task(task: dict, repos_dir: Path) -> dict:
    bare = R.bare_path(repos_dir, task["repo"])
    sha = task["base_commit"]
    files = [p for p in R.list_files(bare, sha) if is_source_path(p)]
    blobs = {p: b for p, b in read_blobs(bare, sha, files).items() if len(b) <= MAX_GOLD_BYTES}
    docs = {p: tokens(p.replace("/", " ")) + tokens(b.decode("utf-8", "replace")) for p, b in blobs.items()}
    ranked = bm25_rank(tokens(task["issue_text"]), docs)
    nlines = {p: R.count_lines(blobs[p]) for p in ranked[: max(KS)]}
    out = {"id": task["id"], "n_docs": len(docs), "n_gold_files": len(task["gold"]), "top": ranked[: max(KS)]}
    for k in KS:
        ep = {
            "gold": task["gold"],
            "neutral": task.get("neutral") or [],
            "entries": [{"path": p, "start": None, "end": None} for p in ranked[:k]],
            "nlines": nlines,
        }
        m = G.grade_episode(ep)
        m["reward"] = G.reward(ep, m)
        out[f"k{k}"] = {key: float(m[key]) for key in METRICS}
    return out


def summarize(per_task: list) -> dict:
    res = {}
    for k in KS:
        res[f"k{k}"] = {m: sum(t[f"k{k}"][m] for t in per_task) / len(per_task) for m in METRICS}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--repos", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    tasks = read_jsonl(a.tasks)
    per_task = [score_task(t, a.repos) for t in tasks]
    single = [t for t in per_task if t["n_gold_files"] == 1]
    multi = [t for t in per_task if t["n_gold_files"] > 1]
    rep = {
        "method": "BM25 over source files (path + contents), issue text as query, top-k files cited whole",
        "params": {"k1": K1, "b": B, "primary_k": PRIMARY_K, "ks": list(KS)},
        "n_tasks": len(per_task),
        "all": summarize(per_task),
        "one_gold_file": summarize(single) if single else None,
        "several_gold_files": summarize(multi) if multi else None,
        "n_one_gold_file": len(single),
        "n_several_gold_files": len(multi),
        "per_task": per_task,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"n_tasks": len(per_task), f"k{PRIMARY_K}": rep["all"][f"k{PRIMARY_K}"]}, indent=1))


if __name__ == "__main__":
    main()
