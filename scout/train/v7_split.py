"""A large-repository dev slice held out of training (v7 data).

The 140 dev tasks come from small repositories (median 160 files) while the eval's have a median of about 1,500,
so dev hides what goes wrong in large trees. This module holds out about 120 tasks of `train_fit.jsonl` whose tree
has at least --min-files files, with a language mix close to the eval's:

- The eval file is read for two things only: the share of each language and, for the report, tree sizes and
  gold-file counts. None of its tasks, gold or trees is used for anything else.
- Quotas: the eval's language shares, restricted to the languages that have candidates (a language the training
  set lacks, such as Ruby, has its share spread over the others), times --n. A language with fewer candidate tasks
  than its quota gives all of them and the rest of its quota goes to the others in proportion to their shares,
  until every quota fits.
- The unit is the repository. Within a language, repositories are taken in the order of sha256(seed:repo), each
  with all its large tasks, until the language's quota is reached (the last one may overshoot by a few tasks). A
  repository's language is the language of most of its large tasks.
- A held-out repository leaves training whole: every task of it, small trees included, goes to the excluded list.
  Only its tasks with at least --min-files files form the slice.

  python -m scout.train.v7_split --tasks ~/.cache/halo-scout/train_fit.jsonl --eval ~/.cache/halo-scout/eval.jsonl \\
      --dev ~/.cache/halo-scout/dev.jsonl --out-dir ~/.cache/halo-scout/v7

Writes under --out-dir: dev_large.jsonl (the slice, task lines as in train_fit), excluded_task_ids.txt (every
train_fit task of a held-out repository), dev_large.report.json (sizes, languages, one against several gold files,
for the slice, dev and eval). The eval pack of the slice is made by scout.data.pack_eval:

  python -m scout.data.pack_eval --tasks v7/dev_large.jsonl --out v7/devpack_large --workers 2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

MIN_FILES = 500
TARGET = 120
SEED = "v7-dev-large"


def _brief(task: dict) -> dict:
    gold = task.get("gold") or []
    if isinstance(gold, str):  # never the case in our files, but the brief must not guess
        raise ValueError(f"task {task.get('id')}: gold is text, not a list")
    return {
        "id": task["id"],
        "repo": task["repo"],
        "language": task.get("language") or "unknown",
        "repo_files": int(task.get("repo_files") or 0),
        "n_gold": len({g["path"] for g in gold}),
    }


def read_briefs(path) -> list:
    """Id, repo, language, tree size and gold-file count of every task of a file, streamed."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(_brief(json.loads(line)))
    return out


def repo_order(repo: str, seed: str = SEED) -> str:
    return hashlib.sha256(f"{seed}:{repo}".encode()).hexdigest()


def quotas(eval_langs: Counter, available: dict, n: int) -> dict:
    """Tasks to take per language: eval shares over the languages with candidates, capped by what is available,
    the rest spread over the uncapped languages in proportion to their shares. Rounded by largest remainder."""
    langs = [lang for lang in eval_langs if available.get(lang, 0) > 0]
    weight = {lang: eval_langs[lang] for lang in langs}
    capped: dict = {}
    left = float(n)
    free = set(langs)
    while True:
        total = sum(weight[lang] for lang in free)
        if not free or total == 0:
            break
        raw = {lang: left * weight[lang] / total for lang in free}
        over = {lang for lang in free if raw[lang] > available[lang]}
        if not over:
            capped.update(raw)
            break
        for lang in over:
            capped[lang] = float(available[lang])
            left -= available[lang]
            free.discard(lang)
    floors = {lang: int(v) for lang, v in capped.items()}
    rest = n - sum(floors.values())
    for lang in sorted(capped, key=lambda x: (-(capped[x] - floors[x]), x)):
        if rest <= 0:
            break
        if floors[lang] < available[lang]:
            floors[lang] += 1
            rest -= 1
    return {lang: q for lang, q in floors.items() if q > 0}


def choose(train: list, eval_tasks: list, n: int = TARGET, min_files: int = MIN_FILES, seed: str = SEED) -> dict:
    """{"repos": held-out repositories, "dev_large": ids of the slice, "excluded": ids of every task of those
    repositories, "quotas": per language}."""
    big = [t for t in train if t["repo_files"] >= min_files]
    by_repo = defaultdict(list)
    for t in big:
        by_repo[t["repo"]].append(t)
    repo_lang = {r: Counter(t["language"] for t in ts).most_common(1)[0][0] for r, ts in by_repo.items()}
    available = Counter()
    for r, ts in by_repo.items():
        available[repo_lang[r]] += len(ts)
    q = quotas(Counter(t["language"] for t in eval_tasks), available, n)
    held = []
    for lang, quota in sorted(q.items()):
        taken = 0
        for r in sorted((r for r in by_repo if repo_lang[r] == lang), key=lambda r: repo_order(r, seed)):
            if taken >= quota:
                break
            held.append(r)
            taken += len(by_repo[r])
    held_set = set(held)
    return {
        "repos": sorted(held_set),
        "dev_large": sorted(t["id"] for t in big if t["repo"] in held_set),
        "excluded": sorted(t["id"] for t in train if t["repo"] in held_set),
        "quotas": dict(sorted(q.items())),
    }


def describe(tasks: list) -> dict:
    """Sizes, languages and gold-file counts of a list of task briefs."""
    if not tasks:
        return {"tasks": 0}
    files = sorted(t["repo_files"] for t in tasks)
    langs = Counter(t["language"] for t in tasks)
    return {
        "tasks": len(tasks),
        "repos": len({t["repo"] for t in tasks}),
        "repo_files_median": statistics.median(files),
        "repo_files_p10": files[int(0.1 * (len(files) - 1))],
        "repo_files_p90": files[int(0.9 * (len(files) - 1))],
        "share_500_or_more": round(sum(f >= MIN_FILES for f in files) / len(files), 3),
        "share_several_gold": round(sum(t["n_gold"] > 1 for t in tasks) / len(tasks), 3),
        "gold_files_mean": round(sum(t["n_gold"] for t in tasks) / len(tasks), 2),
        "languages": {k: v for k, v in langs.most_common()},
        "language_shares": {k: round(v / len(tasks), 3) for k, v in langs.most_common()},
    }


def language_distance(a: dict, b: dict) -> float:
    """Total variation distance between two language-share maps (0 = same mix, 1 = disjoint)."""
    keys = set(a) | set(b)
    return round(0.5 * sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in keys), 3)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", type=Path, required=True, help="train_fit.jsonl")
    ap.add_argument("--eval", type=Path, required=True, help="eval tasks: language shares and report sizes only")
    ap.add_argument("--dev", type=Path, required=True, help="the 140 dev tasks, for the report")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n", type=int, default=TARGET)
    ap.add_argument("--min-files", type=int, default=MIN_FILES)
    ap.add_argument("--seed", default=SEED)
    args = ap.parse_args(argv)
    train = read_briefs(args.tasks)
    ev = read_briefs(args.eval)
    dev = read_briefs(args.dev)
    pick = choose(train, ev, args.n, args.min_files, args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    keep = set(pick["dev_large"])
    with open(args.tasks, encoding="utf-8") as f, open(args.out_dir / "dev_large.jsonl", "w", encoding="utf-8") as o:
        for line in f:
            if line.strip() and json.loads(line)["id"] in keep:
                o.write(line if line.endswith("\n") else line + "\n")
    (args.out_dir / "excluded_task_ids.txt").write_text("".join(i + "\n" for i in pick["excluded"]))
    slice_ = [t for t in train if t["id"] in keep]
    rest = [t for t in train if t["id"] not in set(pick["excluded"])]
    held_owners = {r.split("/", 1)[0].lower() for r in pick["repos"]}
    report = {
        "min_files": args.min_files,
        "target": args.n,
        "seed": args.seed,
        "quotas": pick["quotas"],
        "held_out_repos": len(pick["repos"]),
        "excluded_tasks": len(pick["excluded"]),
        "excluded_small_tree_tasks": len(pick["excluded"]) - len(pick["dev_large"]),
        "owners_also_in_training": sorted(held_owners & {t["repo"].split("/", 1)[0].lower() for t in rest}),
        "dev_large": describe(slice_),
        "dev": describe(dev),
        "eval": describe(ev),
        "training_after": describe(rest),
    }
    for name in ("dev_large", "dev"):
        report[name]["language_distance_to_eval"] = language_distance(
            report[name]["language_shares"], report["eval"]["language_shares"]
        )
    (args.out_dir / "dev_large.report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("quotas", "held_out_repos", "excluded_tasks")}))
    print(json.dumps({k: {x: report[k].get(x) for x in ("tasks", "repo_files_median", "share_several_gold")} for k in ("dev_large", "dev", "eval")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
