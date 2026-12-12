"""Prove that train and eval do not overlap.

Checks, all standard library:
  - no repository and no organisation (owner) in both splits
  - no shared issue: same (repo, issue number), same normalised issue text, or an
    eval issue that links to a train repository on GitHub
  - near duplicates: Jaccard similarity of word 5-gram shingles between every
    train and eval issue text, reported at or above --threshold

  python -m scout.data.check_overlap --train train.jsonl --eval eval.jsonl [--report out.json]

Exit code 1 when any check fails.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict


def _load(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _words(text):
    return re.findall(r"[a-z0-9_]+", (text or "").lower())


def shingles(text, k=5):
    w = _words(text)
    if len(w) < k:
        return {" ".join(w)} if w else set()
    return {" ".join(w[i : i + k]) for i in range(len(w) - k + 1)}


def _issue_key(t):
    if t.get("issue") is not None:
        return (t["repo"].lower(), int(t["issue"]))
    return None


def check(train_path, eval_path, threshold: float = 0.5) -> dict:
    train, ev = _load(train_path), _load(eval_path)
    tr_repos = {t["repo"].lower() for t in train}
    ev_repos = {t["repo"].lower() for t in ev}
    tr_orgs = {r.split("/")[0] for r in tr_repos}
    ev_orgs = {r.split("/")[0] for r in ev_repos}
    shared_issues = sorted({str(k) for k in ({_issue_key(t) for t in train} & {_issue_key(t) for t in ev}) if k})

    def h(t):
        return hashlib.sha1(" ".join(_words(t.get("issue_text"))).encode()).hexdigest()

    tr_hash = {h(t): t["id"] for t in train}
    same_text = [{"train": tr_hash[h(t)], "eval": t["id"]} for t in ev if h(t) in tr_hash]

    links = []
    for t in ev:
        for m in re.finditer(r"github\.com/([\w.-]+/[\w.-]+)/(?:issues|pull)/\d+", t.get("issue_text") or ""):
            if m.group(1).lower() in tr_repos:
                links.append({"eval": t["id"], "repo": m.group(1).lower()})

    # Inverted index on shingles keeps this fast for thousands x hundreds of texts.
    tr_sh = [(t["id"], shingles(t.get("issue_text"))) for t in train]
    index = defaultdict(list)
    for i, (_, s) in enumerate(tr_sh):
        for x in s:
            index[x].append(i)
    near = []
    for t in ev:
        s = shingles(t.get("issue_text"))
        hits = defaultdict(int)
        for x in s:
            for i in index.get(x, ()):
                hits[i] += 1
        for i, inter in hits.items():
            union = len(s) + len(tr_sh[i][1]) - inter
            j = inter / union if union else 0.0
            if j >= threshold:
                near.append({"train": tr_sh[i][0], "eval": t["id"], "jaccard": round(j, 3)})
    near.sort(key=lambda d: -d["jaccard"])

    rep = {
        "n_train": len(train),
        "n_eval": len(ev),
        "n_train_repos": len(tr_repos),
        "n_eval_repos": len(ev_repos),
        "shared_repos": sorted(tr_repos & ev_repos),
        "shared_orgs": sorted(tr_orgs & ev_orgs),
        "shared_issues": shared_issues,
        "same_issue_text": same_text,
        "eval_links_to_train_repos": links,
        "near_duplicates": near,
        "threshold": threshold,
    }
    rep["ok"] = not (rep["shared_repos"] or rep["shared_orgs"] or shared_issues or same_text or links or near)
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--report")
    a = ap.parse_args(argv)
    rep = check(a.train, a.eval, a.threshold)
    if a.report:
        with open(a.report, "w") as f:
            json.dump(rep, f, indent=1)
    summary = {k: (len(v) if isinstance(v, list) else v) for k, v in rep.items()}
    print(json.dumps(summary, indent=1))
    sys.exit(0 if rep["ok"] else 1)


if __name__ == "__main__":
    main()
