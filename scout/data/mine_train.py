"""Build train tasks from public SWE-style datasets with base commit and patch.

Sources (all CC-BY-4.0 on Hugging Face; each row also carries its repo license):
  nebius/SWE-rebench (filtered + test), nebius/SWE-rebench-V2, nebius/Longtail-SWE

Stages:
  download    fetch the parquet files into DATA_DIR/raw
  candidates  gold files from each patch (1 to 6 existing code files, no tests, docs
              or config), drop short or duplicate issues and anything that shares a
              repo or organisation with eval.jsonl
  build       pick tasks (multi-file first, per-repo and per-language caps), fetch each
              base commit with `git fetch --depth 1`, drop repos above 15,000 files,
              clip gold ranges, write train.jsonl

  python -m scout.data.mine_train all --target 2500 --workers 2
"""

from __future__ import annotations

import argparse
import hashlib
import random
import re
import sys
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from scout import repos as R
from scout.data.common import (
    DATA_DIR,
    MAX_REPO_FILES,
    RAW_DIR,
    REPOS_DIR,
    gold_ok,
    is_english,
    issue_names_gold,
    lang_from_paths,
    norm_lang,
    org_of,
    read_jsonl,
    strip_issue_markup,
    write_jsonl,
)
from scout.patch import gold_from_patch

HF = "https://huggingface.co/datasets/nebius"
FILES = {
    "rebench_filtered.parquet": "SWE-rebench/resolve/main/data/filtered-00000-of-00001.parquet",
    "rebench_test0.parquet": "SWE-rebench/resolve/main/data/test-00000-of-00002.parquet",
    "rebench_test1.parquet": "SWE-rebench/resolve/main/data/test-00001-of-00002.parquet",
    "rebench_v2.parquet": "SWE-rebench-V2/resolve/main/data/train-00000-of-00001.parquet",
    "longtail_easy.parquet": "Longtail-SWE/resolve/main/data/easy.parquet",
    "longtail_hard.parquet": "Longtail-SWE/resolve/main/data/hard.parquet",
}
SOURCE = {"rebench": "nebius/SWE-rebench", "v2": "nebius/SWE-rebench-V2", "longtail": "nebius/Longtail-SWE"}
WORK = DATA_DIR / "train_work"


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def download(args):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name, path in FILES.items():
        dst = RAW_DIR / name
        if dst.exists():
            continue
        log("download", name)
        with urllib.request.urlopen(f"{HF}/{path}") as r, open(str(dst) + ".part", "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        (RAW_DIR / (name + ".part")).rename(dst)


def _norm_text(t: str) -> str:
    return re.sub(r"\W+", " ", t.lower()).strip()


def load_rows():
    import pyarrow.parquet as pq

    cols = ["instance_id", "repo", "base_commit", "created_at", "patch", "problem_statement"]
    for name in FILES:
        src = "rebench" if name.startswith("rebench_") and "v2" not in name else ("v2" if "v2" in name else "longtail")
        schema = pq.read_schema(RAW_DIR / name).names
        lic = "license_name" if "license_name" in schema else "license"
        extra = [lic] + (["language"] if "language" in schema else [])
        for r in pq.read_table(RAW_DIR / name, columns=cols + extra).to_pylist():
            r["license"] = r.pop(lic, None)
            r["dataset"] = SOURCE[src]
            r["dataset_language"] = norm_lang(r.pop("language", None)) or ("python" if src == "rebench" else None)
            yield r


def candidates(args):
    eval_path = DATA_DIR / "eval.jsonl"
    eval_repos, eval_orgs = set(), set()
    if eval_path.exists():
        for t in read_jsonl(eval_path):
            eval_repos.add(t["repo"].lower())
            eval_orgs.add(org_of(t["repo"]))
    seen_ids, seen_text = set(), set()
    out, why = [], Counter()
    for r in load_rows():
        if r["instance_id"] in seen_ids:
            why["duplicate id"] += 1
            continue
        seen_ids.add(r["instance_id"])
        repo = r["repo"]
        if not repo or repo.lower() in eval_repos or org_of(repo) in eval_orgs:
            why["shares repo/org with eval"] += 1
            continue
        text = strip_issue_markup(r["problem_statement"] or "")
        if len(text) < 60:
            why["short issue"] += 1
            continue
        if not is_english(text):
            why["not English"] += 1
            continue
        h = hashlib.sha1(_norm_text(text).encode()).hexdigest()
        if h in seen_text:
            why["duplicate issue text"] += 1
            continue
        gold = gold_from_patch(r["patch"] or "")
        if not gold_ok(gold):
            why["gold files out of range"] += 1
            continue
        seen_text.add(h)
        lang = r["dataset_language"] or lang_from_paths([g["path"] for g in gold])
        out.append(
            {
                "id": r["instance_id"].replace("/", "__"),
                "split": "train",
                "source": r["dataset"],
                "source_id": r["instance_id"],
                "repo": repo,
                "language": lang,
                "base_commit": r["base_commit"],
                "issue_created_at": str(r["created_at"]),
                "issue_text": text,
                "gold": gold,
                "patch": r["patch"],
                "license": r["license"],
            }
        )
    WORK.mkdir(parents=True, exist_ok=True)
    write_jsonl(WORK / "candidates.jsonl", out)
    multi = sum(len(c["gold"]) > 1 for c in out)
    log(f"candidates: {len(out)} ({multi} multi-file), dropped {dict(why)}")
    return out


def _fetch(c):
    try:
        bare = R.ensure_commit(REPOS_DIR, c["repo"], c["base_commit"])
        nfiles = len(R.list_files(bare, c["base_commit"]))
        if nfiles > MAX_REPO_FILES:
            return c, {"ok": False, "why": f"{nfiles} files"}
        nl = R.line_counts(bare, c["base_commit"], [g["path"] for g in c["gold"]])
        return c, {"ok": True, "n_files": nfiles, "nlines": nl}
    except Exception as e:
        return c, {"ok": False, "why": str(e)[:200]}


def build(args, cands):
    rng = random.Random(args.seed)
    status_file = WORK / "fetch_status.jsonl"
    status = {s["id"]: s for s in read_jsonl(status_file)} if status_file.exists() else {}
    by_id = {c["id"]: c for c in cands}
    for k in [k for k, s in status.items() if s["ok"] and k in by_id]:
        c = by_id[k]
        if not R.has_commit(R.bare_path(REPOS_DIR, c["repo"]), c["base_commit"]):
            del status[k]  # clone was pruned since: fetch again
    rng.shuffle(cands)
    # Already fetched candidates first, so reruns reuse the local clones (stable sort keeps the shuffle).
    cands.sort(key=lambda c: not (c["id"] in status and status[c["id"]]["ok"]))
    max_multi = round(args.target * args.multi_share)
    max_single = args.target - max_multi
    max_lang = int(args.target * args.max_lang_share)
    per_repo, per_lang = Counter(), Counter()
    big_repos = {s["repo"] for s in status.values() if not s["ok"] and s.get("why", "").endswith(" files")}
    tasks, n_single = [], 0

    def admissible(c):
        single = len(c["gold"]) == 1
        n_multi = len(tasks) - n_single
        return not (
            (single and n_single >= max_single)
            or (not single and n_multi >= max_multi)
            or per_repo[c["repo"]] >= args.per_repo
            or per_lang[c["language"]] >= max_lang
            or c["repo"] in big_repos
            or (c["id"] in status and not status[c["id"]]["ok"])
        )

    def accept(c, st):
        nonlocal n_single
        gold = gold_from_patch(c["patch"], nlines=st["nlines"])
        gold = [g for g in gold if g["path"] in st["nlines"]]
        if not gold_ok(gold):
            return
        if len(gold) == 1 and n_single >= max_single:
            return
        if len(gold) > 1 and len(tasks) - n_single >= max_multi:
            return
        some, every = issue_names_gold(dict(c, gold=gold))
        tasks.append(
            dict(c, gold=gold, repo_files=st["n_files"], issue_names_some_gold=some, issue_names_all_gold=every)
        )
        per_repo[c["repo"]] += 1
        per_lang[c["language"]] += 1
        n_single += len(gold) == 1

    i = 0
    with ThreadPoolExecutor(args.workers) as ex:
        while len(tasks) < args.target and i < len(cands):
            batch = []
            reserved = Counter()
            while len(batch) < args.workers * 4 and i < len(cands):
                c = cands[i]
                i += 1
                if admissible(c) and per_repo[c["repo"]] + reserved[c["repo"]] < args.per_repo:
                    batch.append(c)
                    reserved[c["repo"]] += 1
            todo = [c for c in batch if c["id"] not in status]
            for c, st in ex.map(_fetch, todo):
                status[c["id"]] = {"id": c["id"], "repo": c["repo"], **{k: v for k, v in st.items()}}
                if not st["ok"] and st.get("why", "").endswith(" files"):
                    big_repos.add(c["repo"])
            for c in batch:
                st = status[c["id"]]
                if st["ok"] and len(tasks) < args.target and admissible(c):
                    accept(c, st)
            write_jsonl(status_file, list(status.values()))
            log(f"build: {len(tasks)}/{args.target} tasks, {len(tasks) - n_single} multi, scanned {i}/{len(cands)}")
    tasks.sort(key=lambda t: t["id"])
    write_jsonl(DATA_DIR / "train.jsonl", tasks)
    log(f"train.jsonl: {len(tasks)} tasks, languages={dict(Counter(t['language'] for t in tasks))}")
    return tasks


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["download", "candidates", "build", "all"])
    ap.add_argument("--target", type=int, default=2500)
    ap.add_argument("--multi-share", type=float, default=0.6, help="share of tasks with several gold files")
    ap.add_argument("--per-repo", type=int, default=4)
    ap.add_argument("--max-lang-share", type=float, default=0.45)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.stage in ("download", "all"):
        download(args)
    if args.stage in ("candidates", "all"):
        cands = candidates(args)
    elif args.stage == "build":
        cands = read_jsonl(WORK / "candidates.jsonl")
    if args.stage in ("build", "all"):
        build(args, cands)


if __name__ == "__main__":
    main()
