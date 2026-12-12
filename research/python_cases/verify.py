#!/usr/bin/env python3
"""Check that each hidden Python test fails on the base commit and passes after the fix.

  python3 research/python_cases/verify.py [--case ID ...] [--repeat N] [--keep]

For every case in cases.json this script:

  1. reads the task row (base_commit, patch, gold files) from the cached eval set
     (~/.cache/halo-scout/eval.jsonl);
  2. exports the base tree from the cached bare clone
     (~/.cache/halo-scout/repos/<owner>__<name>.git) with `git archive`;
  3. builds three trees: `base` (as exported), `gold` (base plus the hunks of the
     upstream patch that touch the gold source files only, i.e. what a candidate
     edit replaces) and `merge` (base plus the whole upstream patch: source, tests,
     docs). The merged commit itself is not in the cache, so `merge` is the base
     plus the PR's own diff;
  4. runs `python3 -I /tests/<id>.py` with /repo as the working directory, on a
     fresh copy of each tree, inside a Docker container with no network
     (`--network none`), no capabilities, no new privileges, a non-root user, a
     read-only root filesystem, tmpfs /tmp, and memory, CPU, process and time
     limits. The image is the stock `python:3.12-slim` (stdlib only), never pulled.

Expected: `base` exits non-zero; `gold` and `merge` exit 0 on every repeat.
Writes verification.json next to this file and exits 1 if any case misbehaves.
Nothing here contacts the network: git reads local objects and the image is local.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = Path.home() / ".cache" / "halo-scout"
IMAGE = "python:3.12-slim"
TIMEOUT_S = 600


def sh(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=True, **kw)


def load_rows(eval_path: Path) -> dict[str, dict]:
    rows = {}
    with eval_path.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            rows[row["id"]] = row
    return rows


def patch_paths(patch: str) -> list[str]:
    out = []
    for line in patch.splitlines():
        if line.startswith("diff --git "):
            out.append(line.split(" b/", 1)[1])
    return out


def export_base(row: dict, dest: Path) -> None:
    bare = CACHE / "repos" / (row["repo"].replace("/", "__") + ".git")
    dest.mkdir(parents=True)
    archive = subprocess.Popen(["git", "-C", str(bare), "archive", row["base_commit"]], stdout=subprocess.PIPE)
    sh(["tar", "-x", "-C", str(dest)], stdin=archive.stdout)
    if archive.wait() != 0:
        raise RuntimeError(f"git archive failed for {row['id']}")


def apply_patch(tree: Path, patch: str, include: list[str] | None) -> None:
    cmd = ["git", "apply", "--whitespace=nowarn"]
    for path in include or []:
        cmd.append(f"--include={path}")
    with tempfile.NamedTemporaryFile("w", suffix=".diff", delete=False, encoding="utf-8") as fh:
        fh.write(patch)
        name = fh.name
    try:
        sh([*cmd, name], cwd=tree)
    finally:
        os.unlink(name)


def image_id() -> str:
    res = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", IMAGE],
                         capture_output=True, text=True, check=True)
    return res.stdout.strip()


def run_in_sandbox(tree: Path, test_file: Path, case_id: str) -> dict:
    """Run the test on a throwaway copy of `tree`; return exit code, time and output tail."""
    with tempfile.TemporaryDirectory(prefix="pyc-run-") as tmp:
        repo = Path(tmp) / "repo"
        shutil.copytree(tree, repo, symlinks=True)
        tests = Path(tmp) / "tests"
        tests.mkdir()
        shutil.copy2(test_file, tests / f"{case_id}.py")
        cmd = [
            "docker", "run", "--rm", "--pull", "never",
            "--network", "none",
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--read-only", "--tmpfs", "/tmp:rw,exec,size=512m",
            "--pids-limit", "256", "--memory", "2g", "--cpus", "2",
            "--user", f"{os.getuid()}:{os.getgid()}",
            "-e", "HOME=/tmp", "-e", "LANG=C.UTF-8",
            "-v", f"{repo}:/repo:rw",
            "-v", f"{tests}:/tests:ro",
            "-w", "/repo",
            IMAGE, "timeout", str(TIMEOUT_S - 30), "python3", "-I", f"/tests/{case_id}.py",
        ]
        start = time.monotonic()
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT_S,
                                 errors="replace", check=False)
            code, output = res.returncode, res.stdout + res.stderr
        except subprocess.TimeoutExpired as exc:
            code, output = -1, f"host timeout: {exc}"
        return {"exit": code, "seconds": round(time.monotonic() - start, 2), "tail": output[-3000:]}


def verify_case(case: dict, row: dict, work: Path, repeat: int) -> dict:
    case_id = case["id"]
    test_file = HERE / "tests" / f"{case_id}.py"
    gold_paths = [g["path"] for g in row["gold"]]
    all_paths = patch_paths(row["patch"])
    root = work / case_id
    base = root / "base"
    export_base(row, base)
    gold = root / "gold"
    shutil.copytree(base, gold, symlinks=True)
    apply_patch(gold, row["patch"], gold_paths)
    merge = root / "merge"
    shutil.copytree(base, merge, symlinks=True)
    apply_patch(merge, row["patch"], None)

    runs = {name: [run_in_sandbox(tree, test_file, case_id) for _ in range(repeat)]
            for name, tree in (("base", base), ("gold", gold), ("merge", merge))}
    ok = (all(r["exit"] != 0 for r in runs["base"])
          and all(r["exit"] == 0 for r in runs["gold"])
          and all(r["exit"] == 0 for r in runs["merge"]))
    return {
        "id": case_id,
        "ok": ok,
        "verified_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_commit": row["base_commit"],
        "gold_files": gold_paths,
        "patch_files": all_paths,
        "test_sha256": hashlib.sha256(test_file.read_bytes()).hexdigest(),
        "runs": runs,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", type=Path, default=CACHE / "eval.jsonl")
    ap.add_argument("--case", action="append", help="only these case ids")
    ap.add_argument("--repeat", type=int, default=2, help="runs per tree (default 2, to catch flakiness)")
    ap.add_argument("--out", type=Path, default=HERE / "verification.json")
    ap.add_argument("--keep", action="store_true", help="keep the exported trees")
    args = ap.parse_args()

    cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))["cases"]
    if args.case:
        cases = [c for c in cases if c["id"] in set(args.case)]
    rows = load_rows(args.eval)
    work = Path(tempfile.mkdtemp(prefix="pyc-verify-"))
    results = []
    try:
        for case in cases:
            result = verify_case(case, rows[case["id"]], work, args.repeat)
            results.append(result)
            summary = {k: [r["exit"] for r in v] for k, v in result["runs"].items()}
            print(f"{'PASS' if result['ok'] else 'FAIL'} {case['id']} exits={summary}", flush=True)
    finally:
        if args.keep:
            print(f"trees kept in {work}")
        else:
            shutil.rmtree(work, ignore_errors=True)

    report = {
        "image": IMAGE,
        "image_id": image_id(),
        "sandbox": "docker run --network none --cap-drop ALL --security-opt no-new-privileges "
                   "--read-only --tmpfs /tmp --pids-limit 256 --memory 2g --cpus 2 --user <uid>:<gid>",
        "command": "python3 -I /tests/<id>.py (cwd /repo)",
        "repeat": args.repeat,
        "verified_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "results": results,
    }
    if args.case and args.out.exists():
        # Partial run: merge into the existing report instead of dropping other cases.
        previous = json.loads(args.out.read_text(encoding="utf-8"))
        kept = [r for r in previous.get("results", []) if r["id"] not in {c["id"] for c in cases}]
        report["results"] = sorted(kept + results, key=lambda r: r["id"])
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if all(r["ok"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
