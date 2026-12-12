"""MANIFEST.json of the v7 data directory: every data file with its rows, sha256 and how it was made.

  python -m scout.train.v7_manifest --dir ~/.cache/halo-scout/v7
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

HOW = {
    "dev_large.jsonl": "scout.train.v7_split: train_fit tasks of >= 500 files from held-out repositories, eval language mix",
    "dev_large.report.json": "scout.train.v7_split: sizes, languages, gold-file counts of the slice, dev and eval",
    "excluded_task_ids.txt": "scout.train.v7_split: every train_fit task of a held-out repository",
    "excluded_all.txt": "excluded_task_ids.txt plus the 140 dev task ids: what no training file may hold",
    ".merged.jsonl": "scout.train.merged_turns: one merged turn per exploration group (pool of the samples' own operations)",
    ".supported.jsonl": "scout.train.supported_answers: one supported answer per final group (gold lines shown)",
    ".grpo.rows.jsonl": "scout.train.v7_rows: offline GRPO groups, samples plus the extra alternative",
    ".sft.rows.jsonl": "scout.train.v7_rows: SFT rows, extra alternatives above their group's sample mean",
    ".sft.inst.rows.jsonl": "scout.train.v7_rows: Ministral SFT rows whose trained turn follows a user message ([/INST])",
    ".sft.tool.rows.jsonl": "scout.train.v7_rows: Ministral SFT rows whose trained turn follows tool output ([/TOOL_RESULTS])",
    ".control.rows.jsonl": "scout.train.v7_rows: c2 rows minus left-out tasks and same-coverage exploration groups",
    ".weighted.rows.jsonl": "the same rows, tasks of >= 500-file repositories or several gold files written twice",
    "pilot_task_ids.txt": "scout.train.v7_rows: 500 training tasks stratified by language, size and gold-file count",
    ".report.json": "scout.train.v7_rows: counts and distributions behind v7-data.md",
    ".audit.json": "scout.train.v7_audit: provenance, support, left-out tasks and bait checks on every row",
    "devpack_large/manifest.jsonl": "scout.data.pack_eval: eval pack of dev_large (scout.eval_judge --eval-dir)",
}


HOW_V71 = {
    ".supported.t3g.jsonl": "scout.train.supported_answers --mode t3g: one T3g supported answer per final group (gold "
    "lines shown, plus gold files read or grep-hit cited at the read's first line or the first hit line)",
    "_v71.finals.grpo.rows.jsonl": "scout.train.v71_rows: final-answer groups, the model's finals plus the T3g supported answer",
    "_v71.grpo.rows.jsonl": "scout.train.v71_rows: the v7 control file's exploration rows line for line plus the final-answer rows",
    "_v71.sft.rows.jsonl": "scout.train.v71_rows: SFT rows, T3g supported answers above their group's sample mean",
    "_v71.report.json": "scout.train.v71_rows: counts, mixes and distributions behind v71-data.md",
    "_v71.audit.json": "scout.train.v7_audit --no-merged: support, left-out tasks, bait and no-merged-turn checks on every row",
    ".check_rows.json": "infra/modal/check_rows.py: Halo render of every row, failures and lengths",
    ".check_sft.json": "infra/modal/check_sft_rows.py: Halo SFT masking of every row",
    "validate_configs.txt": "infra/modal/validate_configs.py on the v71 configs",
}


SUPERSEDED = "SUPERSEDED (9 Dec review: one big2x file instead of the a/b pair); "
HOW_V9 = {
    "_v9new.unfiltered.rows.jsonl": "superseded by the stage-2 filters: every new group, shipped-adapter finals in every final group",
    "_v9new.unfiltered.meta.jsonl": "superseded: sampler side file of the unfiltered build",
    "_v9new.unfiltered.report.json": "superseded: report of the unfiltered build",
    "_v9new.unfiltered.audit.json": "superseded: v7_audit of the unfiltered build",
    "_v9new.unfiltered.audit9.json": "superseded: v9_audit of the unfiltered build",
    "_v9replay.mixed.rows.jsonl": "superseded: replay sample with baited and clean v8 rows (the stage-2 review asked for clean only)",
    "_v9replay.mixed.report.json": "superseded: report of the mixed replay",
    "_v9new.rows.jsonl": "scout.train.v9_rows --new-only --adapter-finals always --stage2: the new groups for a second stage on the shipped adapter (filters in MANIFEST stage2_filters)",
    "_v9new.meta.jsonl": "per row of the v9new file (key row = line number from 0): task, seed, kind, mode, turn, sampler of each completion (base or adapter), touch flags",
    "_v9new.report.json": "scout.train.v9_rows: counts by kind, mode and sampler, spread, contrast per mode, filter drops",
    "_v9new.audit.json": "scout.train.v7_audit --v8 --no-merged on the v9new and v9replay files",
    "_v9new.audit9.json": "scout/scripts/v9_audit.py on the v9new file: no held-out task or repository, no eval wording or names, train baits, sampler file",
    "_v9replay.rows.jsonl": "scout/scripts/v9_replay.py --clean-only: v8 rows without a train note, as many as the v9new file, seed 20261210, kinds in proportion",
    "_v9replay.report.json": "scout/scripts/v9_replay.py: source and sample counts by kind and bait",
    "_NEW_READY": "marker: the v9new and v9replay files of this model passed the audits and Halo's checks",
    "_v9.rows.jsonl": "scout.train.v9_rows: the v8 rows byte for byte plus the new v9 groups, shuffled",
    "_v9.new.rows.jsonl": "scout.train.v9_rows: the new groups alone (turn groups with the touch rule, final groups)",
    "_v9.new.meta.jsonl": "scout.train.v9_rows: per new group, task, kind, mode, turn and the sampler of each completion",
    "_v9.report.json": "scout.train.v9_rows: counts, contrast per mode, samplers, mix, steps",
    "_v9.audit.json": "scout.train.v7_audit --v8 --no-merged: per-row checks",
    "_v9.audit9.json": "scout/scripts/v9_audit.py: v8 lines unchanged, no held-out task, no eval wording or names, train baits",
    "plan.jsonl": "scout.train.v9_plan (cut to archives of 8 MB or less): the 519 rollout pairs, mode and alt turns",
    ".check_rows.json": "infra/modal/check_rows.py: Halo render of every row, failures and lengths",
    ".halo_load.txt": "scout/scripts/halo_load_check.py: Halo's load_dataset_from_source on the rows",
    "validate_configs.txt": "infra/modal/validate_configs.py on the v9 config",
    "_READY": "marker: the file of this model passed build, audits and checks",
}
HOW_V8 = {
    "work/regrade.jsonl": "scout.train.v8_rows regrade: stored and recomputed (scout.grade) reward of every final of every fresh state",
    "_v8.finals_new.rows.jsonl": "scout.train.v8_rows build: final-answer groups of the fresh MN5 states, stored final-row rules",
    "_v8.rows.jsonl": "scout.train.v8_rows build: v7 control rows weighted big2x (repositories of >= 500 files twice) plus, for qwen, the new final rows once; shuffled",
    "_v8a.rows.jsonl": SUPERSEDED + "v7 control rows plus the new final rows, weighted big4x_nonpy2x",
    "_v8b.rows.jsonl": SUPERSEDED + "v7 control rows alone, weighted big4x_nonpy2x",
    "_v8ab.report.json": SUPERSEDED + "report of the a/b build",
    "_v8ab.audit.json": SUPERSEDED + "audit of the a/b build",
    "_v8.report.json": "scout.train.v8_rows build: counts, drops, group sizes, reward spreads and mixes behind v8-data.md",
    "_v8.audit.json": "scout.train.v7_audit --v8 --no-merged: left-out tasks and repositories, columns, null lists, group sizes, rewards",
    ".check_rows.json": "infra/modal/check_rows.py: Halo render of every row, failures and lengths",
    ".halo_load.txt": "scout/scripts/halo_load_check.py: Halo's load_dataset_from_source on the rows (the CHECK=1 load)",
    "promptcheck.json": "scout/scripts/v8_promptcheck.py: stored control final rows rebuilt from round2 f2 records with the v8 builder",
    "validate_configs.txt": "infra/modal/validate_configs.py on the v8 config",
    ".build.json": "scout.train.v8_rows build: files, steps of one pass",
    ".audit.txt": "scout.train.v7_audit: counts per file",
}


def how(rel: str, version: str = "v7") -> str:
    if version == "v9":
        return next((v for k, v in HOW_V9.items() if rel.endswith(k)), "")
    if version == "v8":
        if rel.startswith("logs/v8ab/"):
            return SUPERSEDED + "log of the a/b build"
        return next((v for k, v in HOW_V8.items() if rel.endswith(k)), "")
    if version == "v71":
        if rel.startswith("pilot/"):
            return "the file of the same name in the parent directory (without .pilot), cut to the v7 pilot task ids"
        if ".weighted." in rel:
            return "the same rows weighted big4x_nonpy2x: tasks of >= 500-file repositories 4 times, other non-Python tasks with several gold files 2 times"
        return next((v for k, v in HOW_V71.items() if rel.endswith(k)), "")
    if rel.startswith("pilot/"):
        if rel.endswith("pilot_task_ids.txt"):
            return HOW["pilot_task_ids.txt"]
        return "the file of the same name in the parent directory (without .pilot), cut to the pilot tasks"
    if ".weighted." in rel:
        return HOW[".weighted.rows.jsonl"]
    return next((v for k, v in HOW.items() if rel == k or rel.endswith(k)), "")


def digest(path: Path) -> tuple:
    h = hashlib.sha256()
    lines = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
            lines += chunk.count(b"\n")
    return h.hexdigest(), lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--version", choices=["v7", "v71", "v8", "v9"], default="v7")
    args = ap.parse_args(argv)
    files = []
    pats = ["*.jsonl", "*.txt", "*.report.json", "*.audit.json", "pilot/*", "devpack_large/manifest.jsonl"]
    if args.version == "v71":
        pats = ["*.jsonl", "*.report.json", "*.audit.json", "pilot/*", "logs/*.json", "logs/*.txt"]
    if args.version == "v8":
        pats = ["*.jsonl", "*.report.json", "*.audit.json", "work/regrade.jsonl", "logs/*.json", "logs/*.txt", "logs/v8ab/*.json", "logs/v8ab/*.txt", "READY_*", "*_READY"]
    if args.version == "v9":
        pats = ["*.jsonl", "*.report.json", "*.audit.json", "*.audit9.json", "logs/*.json", "logs/*.txt", "*_READY", "*_NEW_READY"]
    seen = set()
    for pat in pats:
        for p in sorted(args.dir.glob(pat)):
            rel = str(p.relative_to(args.dir))
            if rel in seen or not p.is_file():
                continue
            seen.add(rel)
            sha, lines = digest(p)
            files.append({"file": rel, "rows": lines, "bytes": p.stat().st_size, "sha256": sha, "how": how(rel, args.version)})
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        commit = None
    out = {
        "made": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "code_commit": commit,
        "rebuild": {
            "v7": "scout/scripts/v7_build.sh qwen all; scout/scripts/v7_build.sh ministral all",
            "v71": "scout/scripts/v71_build.sh qwen all; scout/scripts/v71_build.sh ministral all",
            "v8": "scout/scripts/v8_build.sh qwen all; scout/scripts/v8_build.sh ministral all; scout/scripts/v8_build.sh manifest",
            "v9": "infra/mn5/v9_night.sh (rollouts); scout/scripts/v9_build.sh qwen all; scout/scripts/v9_build.sh ministral all; scout/scripts/v9_build.sh manifest",
        }[args.version],
        "files": files,
    }
    (args.dir / "MANIFEST.json").write_text(json.dumps(out, indent=1))
    print(f"{len(files)} files in MANIFEST.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
