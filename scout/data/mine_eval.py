"""Mine fresh eval tasks from GitHub: merged PRs linked to an issue, after a cutoff.

Stages (each one caches its output under DATA_DIR/eval_work, so reruns resume):
  discover  popular public repos per language (repo search), minus every repo and
            organisation that appears in the train datasets
  prs       merged PRs since --merged-since that close an issue of the same repo
            created since --issue-since (GraphQL, read only)
  diffs     the merge diff for each candidate (REST compare), gold files from it
  build     fetch base commits (`git fetch --depth 1`), drop repos with more than
            15,000 files, clip gold ranges, select with per-repo caps, write eval.jsonl
  extend    keep eval.jsonl and add tasks up to --target with the same filters,
            issues that name no gold file first

Example, to mine tasks after a later cutoff:
  python -m scout.data.mine_eval all --merged-since 2027-01-01 --issue-since 2026-10-01
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter

from scout import repos as R
from scout.data.common import (
    DATA_DIR,
    MAX_REPO_FILES,
    REPOS_DIR,
    gh_api,
    gh_graphql,
    gold_ok,
    is_bot,
    is_english,
    issue_names_gold,
    lang_from_paths,
    org_of,
    read_jsonl,
    strip_issue_markup,
    train_pool_repos,
    write_jsonl,
)
from scout.patch import gold_from_patch, parse_patch

WORK = DATA_DIR / "eval_work"
LANGS = [
    "Python",
    "TypeScript",
    "JavaScript",
    "Go",
    "Rust",
    "Java",
    "C#",
    "Ruby",
    "PHP",
    "Kotlin",
    "C++",
    "Swift",
    "Dart",
    "Elixir",
    "Scala",
]
STAR_BANDS = ["300..1500", "1500..8000", "8000..80000"]


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def discover(args):
    out = WORK / "repos.json"
    if out.exists() and not args.force:
        return json.loads(out.read_text())
    pool = train_pool_repos()
    pool_orgs = {org_of(r) for r in pool}
    found = {}
    for lang in LANGS:
        for band in STAR_BANDS:
            q = f"language:{json.dumps(lang)} stars:{band} pushed:>={args.pushed_since} archived:false fork:false is:public"
            for page in (1, 2):
                res = gh_api(
                    "search/repositories", fields={"q": q, "per_page": "100", "page": str(page), "sort": "updated"}
                )
                for it in res.get("items", []):
                    name = it["full_name"]
                    if name.lower() in pool or org_of(name) in pool_orgs:
                        continue
                    found[name] = {
                        "repo": name,
                        "stars": it["stargazers_count"],
                        "size_kb": it["size"],
                        "language": it.get("language"),
                        "license": (it.get("license") or {}).get("spdx_id"),
                    }
                if len(res.get("items", [])) < 100:
                    break
            log(f"discover {lang} {band}: {len(found)} repos so far")
    repos = sorted(found.values(), key=lambda r: r["repo"])
    out.write_text(json.dumps(repos, indent=0))
    return repos


PR_FIELDS = """
  nameWithOwner stargazerCount isFork isArchived diskUsage licenseInfo { spdxId }
  primaryLanguage { name }
  pullRequests(states: MERGED, first: 30, orderBy: {field: UPDATED_AT, direction: DESC}) {
    nodes {
      number title mergedAt createdAt changedFiles author { login }
      mergeCommit { oid parents(first: 2) { nodes { oid } } }
      closingIssuesReferences(first: 3) {
        nodes { number title body createdAt author { login } repository { nameWithOwner } }
      }
    }
  }"""


def prs(args, repos):
    out = WORK / "pr_candidates.jsonl"
    done_file = WORK / "pr_scanned.txt"
    scanned = set(done_file.read_text().split()) if done_file.exists() else set()
    cands = read_jsonl(out) if out.exists() else []
    todo = [
        r
        for r in repos
        if r["repo"] not in scanned
        and r.get("license")
        and r["license"] != "NOASSERTION"
        and r["size_kb"] < args.max_size_kb
    ]
    random.Random(args.seed).shuffle(todo)  # interleave languages so a partial scan covers all of them
    if len(cands) >= args.max_candidates:
        todo = []
    log(f"prs: {len(todo)} repos to scan, {len(cands)} candidates so far")
    for i in range(0, len(todo), 4):
        batch = todo[i : i + 4]
        parts = []
        for j, r in enumerate(batch):
            owner, name = r["repo"].split("/", 1)
            parts.append(f"r{j}: repository(owner: {json.dumps(owner)}, name: {json.dumps(name)}) {{{PR_FIELDS}}}")
        try:
            data = gh_graphql("query {" + "\n".join(parts) + "}")
        except RuntimeError as e:
            log("graphql batch failed", e)
            continue
        for j, r in enumerate(batch):
            node = data.get(f"r{j}")
            scanned.add(r["repo"])
            if not node or node["isFork"] or node["isArchived"]:
                continue
            for pr in node["pullRequests"]["nodes"]:
                if not pr["mergedAt"] or pr["mergedAt"] < args.merged_since or not pr["mergeCommit"]:
                    continue
                if is_bot((pr.get("author") or {}).get("login")) or not 1 <= pr["changedFiles"] <= 40:
                    continue
                issues = [
                    x
                    for x in pr["closingIssuesReferences"]["nodes"]
                    if x["repository"]["nameWithOwner"] == node["nameWithOwner"]
                    and x["createdAt"] >= args.issue_since
                    and not is_bot((x.get("author") or {}).get("login"))
                ]
                if not issues:
                    continue
                iss = issues[0]
                body = strip_issue_markup(iss.get("body") or "")
                if len(body) < 60:
                    continue
                parents = [p["oid"] for p in pr["mergeCommit"]["parents"]["nodes"]]
                cands.append(
                    {
                        "repo": node["nameWithOwner"],
                        "pr": pr["number"],
                        "pr_title": pr["title"],
                        "pr_created_at": pr["createdAt"],
                        "merged_at": pr["mergedAt"],
                        "changed_files": pr["changedFiles"],
                        "merge_commit": pr["mergeCommit"]["oid"],
                        "base_commit": parents[0] if parents else None,
                        "issue": iss["number"],
                        "issue_created_at": iss["createdAt"],
                        "issue_title": iss["title"],
                        "issue_body": body,
                        "all_issues": [x["number"] for x in issues],
                        "stars": node["stargazerCount"],
                        "disk_kb": node["diskUsage"],
                        "license": (node.get("licenseInfo") or {}).get("spdxId"),
                        "primary_language": (node.get("primaryLanguage") or {}).get("name"),
                    }
                )
        write_jsonl(out, cands)
        done_file.write_text("\n".join(sorted(scanned)))
        log(f"prs: scanned {len(scanned)} repos, {len(cands)} candidates")
        if len(cands) >= args.max_candidates:
            break
    return cands


def diffs(args, cands):
    out = WORK / "diffs.jsonl"
    have = {(d["repo"], d["pr"]): d for d in read_jsonl(out)} if out.exists() else {}
    seen_issue = set()
    for c in cands:
        key = (c["repo"], c["pr"])
        if key in have or not c["base_commit"]:
            continue
        if (c["repo"], c["issue"]) in seen_issue:
            continue
        seen_issue.add((c["repo"], c["issue"]))
        rec = {"repo": c["repo"], "pr": c["pr"], "ok": False}
        try:
            patch = gh_api(
                f"repos/{c['repo']}/compare/{c['base_commit']}...{c['merge_commit']}",
                accept="application/vnd.github.diff",
                raw=True,
            )
        except RuntimeError as e:
            rec["why"] = f"compare: {str(e)[:120]}"
            patch = None
        if patch is not None:
            files = parse_patch(patch)
            gold = gold_from_patch(patch)
            if len(files) != c["changed_files"]:
                rec["why"] = f"diff has {len(files)} files, PR has {c['changed_files']} (rebase merge?)"
            elif not gold_ok(gold):
                rec["why"] = f"{len(gold)} gold files"
            elif len(patch) > 400_000:
                rec["why"] = "patch too large"
            else:
                rec.update(ok=True, patch=patch, gold=gold)
        have[key] = rec
        if len(have) % 25 == 0:
            write_jsonl(out, list(have.values()))
            log(f"diffs: {len(have)} done, {sum(d['ok'] for d in have.values())} usable")
    write_jsonl(out, list(have.values()))
    return have


def build(args, cands, diffs_by_key):
    rng = random.Random(args.seed)
    usable = []
    for c in cands:
        d = diffs_by_key.get((c["repo"], c["pr"]))
        if d and d.get("ok"):
            if not is_english(c["issue_title"] + "\n" + c["issue_body"]):
                continue
            d = dict(d, gold=gold_from_patch(d["patch"]))  # recompute with the current source filter
            if gold_ok(d["gold"]):
                usable.append((c, d))
    rng.shuffle(usable)
    # Fixed quotas for one vs several gold files; the shuffle decides which tasks fill them.
    per_repo, per_org, langs = Counter(), Counter(), Counter()
    status_file = WORK / "build_status.jsonl"
    status = {(s["repo"], s["pr"]): s for s in read_jsonl(status_file)} if status_file.exists() else {}
    tasks = []
    n_multi = n_single = 0
    max_multi = round(args.target * args.multi_share)
    max_single = args.target - max_multi
    for c, d in usable:
        if len(tasks) >= args.target:
            break
        single = len(d["gold"]) == 1
        if (single and n_single >= max_single) or (not single and n_multi >= max_multi):
            continue
        if per_repo[c["repo"]] >= args.per_repo or per_org[org_of(c["repo"])] >= args.per_org:
            continue
        key = (c["repo"], c["pr"])
        st = status.get(key)
        if st and not st.get("ok"):
            continue
        try:
            bare = R.ensure_commit(REPOS_DIR, c["repo"], c["base_commit"])
            nfiles = len(R.list_files(bare, c["base_commit"]))
            if nfiles > MAX_REPO_FILES:
                status[key] = {"repo": c["repo"], "pr": c["pr"], "ok": False, "why": f"{nfiles} files"}
                continue
            nl = R.line_counts(bare, c["base_commit"], [g["path"] for g in d["gold"]])
        except Exception as e:  # fetch failures, timeouts
            status[key] = {"repo": c["repo"], "pr": c["pr"], "ok": False, "why": str(e)[:200]}
            continue
        finally:
            write_jsonl(status_file, list(status.values()))
        gold = gold_from_patch(d["patch"], nlines=nl)
        gold = [g for g in gold if g["path"] in nl]
        if not gold_ok(gold) or (len(gold) == 1) != single:
            continue
        status[key] = {"repo": c["repo"], "pr": c["pr"], "ok": True, "n_files": nfiles}
        lang = lang_from_paths([g["path"] for g in gold], c["primary_language"])
        tasks.append(
            {
                "id": f"{c['repo'].replace('/', '__')}-{c['pr']}",
                "split": "eval",
                "source": "github-pr",
                "repo": c["repo"],
                "language": lang,
                "base_commit": c["base_commit"],
                "merge_commit": c["merge_commit"],
                "pr": c["pr"],
                "issue": c["issue"],
                "issue_created_at": c["issue_created_at"],
                "pr_created_at": c["pr_created_at"],
                "merged_at": c["merged_at"],
                "issue_text": (c["issue_title"] + "\n\n" + c["issue_body"]).strip(),
                "gold": gold,
                "patch": d["patch"],
                "license": c["license"],
                "repo_files": nfiles,
                "stars": c["stars"],
            }
        )
        per_repo[c["repo"]] += 1
        per_org[org_of(c["repo"])] += 1
        langs[lang] += 1
        n_single += single
        n_multi += not single
        log(f"build: {len(tasks)} tasks ({n_multi} multi) {c['repo']}#{c['pr']} {lang} {len(gold)} gold")
    write_jsonl(status_file, list(status.values()))
    tasks.sort(key=lambda t: t["id"])
    write_jsonl(DATA_DIR / "eval.jsonl", tasks)
    log(f"eval.jsonl: {len(tasks)} tasks, multi={n_multi}, languages={dict(langs)}")
    return tasks


def extend(args, cands, diffs_by_key):
    """Add tasks to the existing eval.jsonl up to --target, keeping every current task.

    Same filters as build. Candidates whose issue names no gold file come first,
    then those that name some, then those that name all; the shuffle orders each
    group. The multi-file share aims at --multi-share of the final total.
    """
    path = DATA_DIR / "eval.jsonl"
    tasks = read_jsonl(path) if path.exists() else []
    have = {(t["repo"], t["pr"]) for t in tasks}
    have_issue = {(t["repo"], t["issue"]) for t in tasks}
    per_repo = Counter(t["repo"] for t in tasks)
    per_org = Counter(org_of(t["repo"]) for t in tasks)
    n_multi = sum(len(t["gold"]) > 1 for t in tasks)
    max_multi = round(args.target * args.multi_share)
    max_single = args.target - max_multi
    n_single = len(tasks) - n_multi
    usable = []
    for c in cands:
        key = (c["repo"], c["pr"])
        d = diffs_by_key.get(key)
        if key in have or (c["repo"], c["issue"]) in have_issue or not d or not d.get("ok"):
            continue
        if not is_english(c["issue_title"] + "\n" + c["issue_body"]):
            continue
        gold = gold_from_patch(d["patch"])
        if not gold_ok(gold):
            continue
        some, every = issue_names_gold({"issue_text": c["issue_title"] + "\n\n" + c["issue_body"], "gold": gold})
        usable.append((0 if not some else 1 if not every else 2, c, d))
    rng = random.Random(args.seed)
    rng.shuffle(usable)
    usable.sort(key=lambda x: x[0])  # stable: shuffled within each naming group
    status_file = WORK / "build_status.jsonl"
    status = {(s["repo"], s["pr"]): s for s in read_jsonl(status_file)} if status_file.exists() else {}
    added = Counter()
    for prio, c, d in usable:
        if len(tasks) >= args.target:
            break
        single = len(gold_from_patch(d["patch"])) == 1
        if (single and n_single >= max_single) or (not single and n_multi >= max_multi):
            continue
        if per_repo[c["repo"]] >= args.per_repo or per_org[org_of(c["repo"])] >= args.per_org:
            continue
        if (c["repo"], c["issue"]) in have_issue:
            continue
        key = (c["repo"], c["pr"])
        st = status.get(key)
        if st and not st.get("ok"):
            continue
        try:
            bare = R.ensure_commit(REPOS_DIR, c["repo"], c["base_commit"])
            nfiles = len(R.list_files(bare, c["base_commit"]))
            if nfiles > MAX_REPO_FILES:
                status[key] = {"repo": c["repo"], "pr": c["pr"], "ok": False, "why": f"{nfiles} files"}
                continue
            paths = [p for p, info in parse_patch(d["patch"]).items() if not info["new"]]
            nl = R.line_counts(bare, c["base_commit"], paths)
        except Exception as e:  # fetch failures, timeouts
            status[key] = {"repo": c["repo"], "pr": c["pr"], "ok": False, "why": str(e)[:200]}
            continue
        finally:
            write_jsonl(status_file, list(status.values()))
        gold = [g for g in gold_from_patch(d["patch"], nlines=nl) if g["path"] in nl]
        if not gold_ok(gold) or (len(gold) == 1) != single:
            continue
        status[key] = {"repo": c["repo"], "pr": c["pr"], "ok": True, "n_files": nfiles}
        lang = lang_from_paths([g["path"] for g in gold], c["primary_language"])
        t = {
            "id": f"{c['repo'].replace('/', '__')}-{c['pr']}",
            "split": "eval",
            "source": "github-pr",
            "repo": c["repo"],
            "language": lang,
            "base_commit": c["base_commit"],
            "merge_commit": c["merge_commit"],
            "pr": c["pr"],
            "issue": c["issue"],
            "issue_created_at": c["issue_created_at"],
            "pr_created_at": c["pr_created_at"],
            "merged_at": c["merged_at"],
            "issue_text": (c["issue_title"] + "\n\n" + c["issue_body"]).strip(),
            "gold": gold,
            "patch": d["patch"],
            "license": c["license"],
            "repo_files": nfiles,
            "stars": c["stars"],
        }
        t["issue_names_some_gold"], t["issue_names_all_gold"] = issue_names_gold(t)
        tasks.append(t)
        have_issue.add((c["repo"], c["issue"]))
        per_repo[c["repo"]] += 1
        per_org[org_of(c["repo"])] += 1
        n_single += single
        n_multi += not single
        added[prio] += 1
        log(f"extend: {len(tasks)} tasks ({n_multi} multi) {c['repo']}#{c['pr']} {lang} {len(gold)} gold")
    write_jsonl(status_file, list(status.values()))
    tasks.sort(key=lambda t: t["id"])
    write_jsonl(path, tasks)
    log(
        f"eval.jsonl: {len(tasks)} tasks, multi={n_multi}; added by naming group "
        f"(0 none, 1 some, 2 all): {dict(added)}"
    )
    return tasks


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["discover", "prs", "diffs", "build", "all", "extend"])
    ap.add_argument("--merged-since", default="2026-10-01")
    ap.add_argument("--issue-since", default="2026-07-01")
    ap.add_argument("--pushed-since", default="2026-11-01")
    ap.add_argument("--target", type=int, default=150)
    ap.add_argument("--multi-share", type=float, default=0.5, help="share of tasks with several gold files")
    ap.add_argument("--per-repo", type=int, default=3)
    ap.add_argument("--per-org", type=int, default=4)
    ap.add_argument("--max-size-kb", type=int, default=1_500_000)
    ap.add_argument("--max-candidates", type=int, default=1500, help="stop the PR scan after this many")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    WORK.mkdir(parents=True, exist_ok=True)
    order = ["discover", "prs", "diffs", "build"]
    last = order.index("build" if args.stage in ("all", "extend") else args.stage)
    repos = discover(args)
    if last >= 1:
        cands = prs(args, repos)
    if last >= 2:
        dd = diffs(args, cands)
    if args.stage == "extend":
        extend(args, cands, dd)
    elif last >= 3:
        build(args, cands, dd)


if __name__ == "__main__":
    main()
