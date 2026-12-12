"""Fix the external evaluation set: Loc-Bench V1 tasks with no overlap with our data.

Loc-Bench V1 (`czlll/Loc-Bench_V1`, LocAgent, arXiv:2503.09089) is a public code-localization benchmark: 560 real
GitHub issues of Python repositories, each with the merged patch that fixed it. This script picks, from that
benchmark alone, the tasks our scout is scored on, and writes the choice down before any model runs.

Every rule is decided here, applied in this order, and recorded per instance in `selection.json`:

  1. repo_in_our_tasks      the repository appears in our train, dev or eval tasks
  2. repo_in_mining_pool    the repository appears in any public dataset our training tasks were mined from
                            (nebius/SWE-rebench, SWE-rebench-V2, Longtail-SWE: the parquet files in raw/)
  3. org_shared             the GitHub owner owns any repository of rules 1 or 2
  4. links_to_our_repo      the issue text links to an issue or pull request of a repository of rules 1 or 2
  5. same_issue_text        the normalised issue text equals one of our tasks' issue texts
  6. near_duplicate         word 5-gram Jaccard similarity >= 0.5 with one of our tasks' issue texts
  7. short_issue            issue text under 60 characters (our training filter)
  8. not_english            more than 10 % of the letters are non-ASCII (our training filter)
  9. fetch_failed           the base commit cannot be fetched from GitHub
 10. too_many_files         the tree at the base commit has more than 15,000 files (our mining limit)
 11. gold_invalid           the gold computed by our own rules (scout.patch.gold_from_patch: existing source
                            files the patch changes, tests and docs neutral) is not 1 to 6 files with lines
 12. repo_cap               more than 3 surviving tasks of one repository (our eval's per-repository cap); the
                            kept 3 are the lowest sha256 of the instance id, an order no model output can affect

Our data is read from SCOUT_DATA_DIR (default ~/.cache/halo-scout): train.jsonl, dev.jsonl, eval.jsonl and
raw/*.parquet. `selection.json` stores only their sha256 and counts, never their contents.

    python -m research.external.locbench.select_tasks --out ~/.cache/halo-scout/extbench/locbench \\
        --record research/external/locbench/selection.json --workers 2

Outputs: <out>/tasks.jsonl (the selected tasks in scout's task format, for scout.data.pack_eval) and the record.
A rerun with the same inputs writes the same record byte for byte; `--check` exits 1 if it would change it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scout import repos as R
from scout.data.check_overlap import _words, shingles
from scout.data.common import (
    DATA_DIR,
    MAX_REPO_FILES,
    gold_ok,
    is_english,
    lang_from_paths,
    naming_fields,
    org_of,
    read_jsonl,
    strip_issue_markup,
    train_pool_repos,
    write_jsonl,
)
from scout.patch import gold_from_patch, neutral_paths

DATASET = "czlll/Loc-Bench_V1"
REVISION = "c44cf3b74e07ca642cec841b471a9939907c12a7"  # dataset commit read on 2026-12-12
PARQUET = "data/test-00000-of-00001.parquet"
NEAR_DUP = 0.5
MIN_ISSUE_CHARS = 60
PER_REPO = 3
OUR_TASK_FILES = ("train.jsonl", "dev.jsonl", "eval.jsonl")
LINK_RX = re.compile(r"github\.com/([\w.-]+/[\w.-]+)/(?:issues|pull)/\d+")
RULES = (
    "repo_in_our_tasks",
    "repo_in_mining_pool",
    "org_shared",
    "links_to_our_repo",
    "same_issue_text",
    "near_duplicate",
    "short_issue",
    "not_english",
    "fetch_failed",
    "too_many_files",
    "gold_invalid",
    "repo_cap",
)


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def norm_hash(text: str) -> str:
    return hashlib.sha1(" ".join(_words(text)).encode()).hexdigest()


class Ours:
    """What we must not overlap: repositories, owners and issue texts of our data."""

    def __init__(self, tasks: list, pool_repos: set):
        self.task_repos = {t["repo"].lower() for t in tasks}
        self.pool_repos = {r.lower() for r in pool_repos}
        self.all_repos = self.task_repos | self.pool_repos
        self.orgs = {org_of(r) for r in self.all_repos}
        self.text_hashes = {norm_hash(t.get("issue_text") or "") for t in tasks}
        self.shingles = [shingles(t.get("issue_text")) for t in tasks]
        self.index: dict = {}
        for i, s in enumerate(self.shingles):
            for x in s:
                self.index.setdefault(x, []).append(i)

    def max_jaccard(self, text: str) -> float:
        s = shingles(text)
        hits: Counter = Counter()
        for x in s:
            for i in self.index.get(x, ()):
                hits[i] += 1
        best = 0.0
        for i, inter in hits.items():
            union = len(s) + len(self.shingles[i]) - inter
            best = max(best, inter / union if union else 0.0)
        return best

    def text_rule(self, repo: str, text: str) -> str | None:
        """The first of rules 1 to 8 that excludes an instance, or None."""
        r = repo.lower()
        if r in self.task_repos:
            return "repo_in_our_tasks"
        if r in self.pool_repos:
            return "repo_in_mining_pool"
        if org_of(r) in self.orgs:
            return "org_shared"
        if any(m.group(1).lower() in self.all_repos for m in LINK_RX.finditer(text)):
            return "links_to_our_repo"
        if norm_hash(text) in self.text_hashes:
            return "same_issue_text"
        if self.max_jaccard(text) >= NEAR_DUP:
            return "near_duplicate"
        if len(text) < MIN_ISSUE_CHARS:
            return "short_issue"
        if not is_english(text):
            return "not_english"
        return None


def cap_order(instance_id: str) -> str:
    return hashlib.sha256(instance_id.encode()).hexdigest()


def apply_repo_cap(ids_by_repo: dict, per_repo: int = PER_REPO) -> set:
    """Ids kept: per repository, the `per_repo` lowest sha256 of the instance id."""
    keep = set()
    for ids in ids_by_repo.values():
        keep |= set(sorted(ids, key=cap_order)[:per_repo])
    return keep


def to_task(row: dict, text: str, gold: list, n_files: int) -> dict:
    task = {
        "id": row["instance_id"],
        "split": "external",
        "source": f"{DATASET}@{REVISION[:12]}",
        "source_id": row["instance_id"],
        "repo": row["repo"],
        "language": lang_from_paths([g["path"] for g in gold], "python"),
        "base_commit": row["base_commit"],
        "issue_created_at": int(row["created_at"]),
        "issue_text": text,
        "gold": gold,
        "neutral": neutral_paths(row["patch"], gold),
        "patch": row["patch"],
        "license": None,
        "repo_files": n_files,
        "locbench_category": row.get("category"),
    }
    task.update(naming_fields(task))
    return task


def tree_check(row: dict, repos_dir: Path) -> tuple:
    """(rule or None, task or None) for rules 9 to 11."""
    try:
        bare = R.ensure_commit(repos_dir, row["repo"], row["base_commit"])
        n_files = len(R.list_files(bare, row["base_commit"]))
    except Exception:
        return "fetch_failed", None
    if n_files > MAX_REPO_FILES:
        return "too_many_files", None
    paths = [g["path"] for g in gold_from_patch(row["patch"])]
    stats = R.blob_stats(bare, row["base_commit"], paths)
    nlines = {p: n for p, (n, _) in stats.items()}
    sizes = {p: b for p, (_, b) in stats.items()}
    gold = [g for g in gold_from_patch(row["patch"], nlines=nlines, sizes=sizes) if g["path"] in nlines]
    if not gold_ok(gold):
        return "gold_invalid", None
    return None, to_task(row, row["_text"], gold, n_files)


def load_benchmark(path) -> list:
    import pyarrow.parquet as pq

    rows = pq.read_table(path).to_pylist()
    rows.sort(key=lambda r: r["instance_id"])
    if len({r["instance_id"] for r in rows}) != len(rows):
        raise SystemExit("duplicate instance ids in the benchmark")
    return rows


def select(rows: list, ours: Ours, repos_dir: Path, workers: int) -> tuple:
    """(decisions {instance_id: rule or "selected"}, selected tasks sorted by id)."""
    decision: dict = {}
    survivors = []
    for row in rows:
        text = strip_issue_markup(row["problem_statement"] or "")
        rule = ours.text_rule(row["repo"], text)
        if rule:
            decision[row["instance_id"]] = rule
        else:
            survivors.append(dict(row, _text=text))
    with ThreadPoolExecutor(workers) as ex:
        checked = list(ex.map(lambda r: (r, *tree_check(r, repos_dir)), survivors))
    valid: dict = {}
    by_repo: dict = {}
    for row, rule, task in checked:
        if rule:
            decision[row["instance_id"]] = rule
        else:
            valid[task["id"]] = task
            by_repo.setdefault(task["repo"], []).append(task["id"])
    keep = apply_repo_cap(by_repo)
    for i in valid:
        decision[i] = "selected" if i in keep else "repo_cap"
    tasks = sorted((valid[i] for i in keep), key=lambda t: t["id"])
    return dict(sorted(decision.items())), tasks


def record(rows, decision, tasks, bench_sha, our_files, pool_files) -> dict:
    counts = Counter(decision.values())
    return {
        "benchmark": {"dataset": DATASET, "revision": REVISION, "file": PARQUET, "sha256": bench_sha, "n": len(rows)},
        "our_data": {
            "task_files": our_files,
            "mining_pool_files": pool_files,
            "note": "sha256 and counts only; the contents stay private",
        },
        "rules": list(RULES),
        "params": {"near_duplicate_jaccard": NEAR_DUP, "min_issue_chars": MIN_ISSUE_CHARS, "per_repo": PER_REPO,
                   "max_repo_files": MAX_REPO_FILES},
        "counts": {k: counts.get(k, 0) for k in (*RULES, "selected")},
        "selected": [
            {
                "id": t["id"],
                "repo": t["repo"],
                "base_commit": t["base_commit"],
                "n_gold_files": len(t["gold"]),
                "gold_sha256": hashlib.sha256(json.dumps(t["gold"], sort_keys=True).encode()).hexdigest(),
                "issue_sha256": hashlib.sha256(t["issue_text"].encode()).hexdigest(),
            }
            for t in tasks
        ],
        "selected_sha256": hashlib.sha256(
            "".join(json.dumps(t, sort_keys=True, ensure_ascii=False) + "\n" for t in tasks).encode()
        ).hexdigest(),
        "decisions": decision,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR, help="our data (train/dev/eval.jsonl, raw/)")
    ap.add_argument("--out", type=Path, required=True, help="where tasks.jsonl and the clones go")
    ap.add_argument("--record", type=Path, required=True, help="selection record (committed)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--check", action="store_true", help="exit 1 if the record would change")
    a = ap.parse_args(argv)

    from huggingface_hub import hf_hub_download

    bench_path = hf_hub_download(DATASET, PARQUET, repo_type="dataset", revision=REVISION, token=False)
    rows = load_benchmark(bench_path)
    our_tasks, our_files = [], {}
    for name in OUR_TASK_FILES:
        p = a.data_dir / name
        ts = read_jsonl(p)
        our_tasks += ts
        our_files[name] = {"sha256": sha256_file(p), "n": len(ts)}
    pool_files = {p.name: sha256_file(p) for p in sorted((a.data_dir / "raw").glob("*.parquet"))}
    if not pool_files:
        raise SystemExit(f"no mining-pool parquet files under {a.data_dir / 'raw'}")
    ours = Ours(our_tasks, train_pool_repos(a.data_dir / "raw"))

    a.out.mkdir(parents=True, exist_ok=True)
    decision, tasks = select(rows, ours, a.out / "repos", a.workers)
    rec = record(rows, decision, tasks, sha256_file(bench_path), our_files, pool_files)
    text = json.dumps(rec, indent=1, sort_keys=True) + "\n"
    if a.check:
        old = a.record.read_text() if a.record.exists() else ""
        if old != text:
            print("selection record would change", file=sys.stderr)
            sys.exit(1)
    else:
        a.record.parent.mkdir(parents=True, exist_ok=True)
        a.record.write_text(text)
    write_jsonl(a.out / "tasks.jsonl", tasks)
    print(json.dumps({"counts": rec["counts"], "selected_sha256": rec["selected_sha256"]}, indent=1))


if __name__ == "__main__":
    main()
