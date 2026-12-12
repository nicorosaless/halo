"""Local launcher for Hugging Face Jobs: stage inputs, start training and eval jobs, watch them and add up the cost.

    set -a; . .secrets/hf.env; set +a          # HF_TOKEN, never echoed
    python infra/hfjobs/launch.py stage --halo-checkout ~/src/halo-private --branch scout-ft-mistral \
        --config infra/hfjobs/configs/ministral3-8b-lora-retrain-lr3e-5.yaml --rows <rows.jsonl> [--devpack <dir>]
    python infra/hfjobs/launch.py train --run <name> --config <config name> --rows <rows name> --timeout 8.5h
    python infra/hfjobs/launch.py run --name <job name> --timeout 3h --inputs-dir devpack \
        --adapter a400=nicorosales/halo-scout-jobs-ckpt-<run>:checkpoint-400 \
        --step "dev-a400-s0::python -m scout.eval_judge --model <m> --adapter /opt/adapters/a400 --seed 0 \
                --eval-dir {inputs}/devpack --out {out}"
    python infra/hfjobs/launch.py status            # every job of this launcher, with duration and cost
    python infra/hfjobs/launch.py cancel <job id>

Every repository it creates is private and named nicorosales/halo-scout-jobs-*. Every job gets a hard timeout, and a
job whose whole timeout would take the spending (jobs of this launcher, by their recorded durations) past --budget is
refused. The token goes to a job only through the Jobs `secrets` field.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan as P  # noqa: E402

HERE = Path(__file__).resolve().parent
LEDGER = Path.home() / ".cache/halo-scout/hfjobs/ledger.jsonl"
LABEL = {"project": "halo-scout-jobs"}
DEFAULT_BUDGET = 100.0


def api():
    from huggingface_hub import HfApi

    if not os.environ.get("HF_TOKEN"):
        raise SystemExit("HF_TOKEN is not set: set -a; . .secrets/hf.env; set +a")
    return HfApi()


def secrets() -> dict:
    return {"HF_TOKEN": os.environ["HF_TOKEN"]}


def ledger_add(entry: dict) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a") as f:
        f.write(json.dumps(entry) + "\n")


def our_jobs(hf) -> list:
    return [j for j in hf.list_jobs() if (j.labels or {}).get("project") == LABEL["project"]
            or (j.labels or {}).get("name", "").startswith(P.REPO_PREFIX)]


def job_seconds(j) -> float:
    """Seconds to bill, counted from creation (scheduling included, the cautious reading). For a job that has not
    finished, the recorded durations lag, so the clock is used up to now."""
    end = j.finished_at or (_ledger_cancel_time(j.id) if j.status.stage == "CANCELED" else None) \
        or datetime.now(timezone.utc)
    clock = max(0.0, (end - j.created_at).total_seconds())
    recorded = float(j.durations.total_secs) if j.durations and j.durations.total_secs else 0.0
    return max(clock, recorded)


def spent(hf) -> float:
    return sum(P.job_cost(job_seconds(j), j.flavor) for j in our_jobs(hf) if j.flavor in P.PRICE_PER_HOUR)


def committed(hf) -> float:
    """Spent by finished jobs plus the worst case of unfinished ones (their whole timeout)."""
    total = 0.0
    for j in our_jobs(hf):
        if j.flavor not in P.PRICE_PER_HOUR:
            continue
        secs = job_seconds(j)
        if j.status.stage in ("RUNNING", "SCHEDULING", "PENDING", "STARTING") and getattr(j, "timeout", None):
            secs = max(secs, float(j.timeout))
        elif j.status.stage in ("RUNNING", "SCHEDULING", "PENDING", "STARTING"):
            secs = max(secs, _ledger_timeout(j.id) or secs)
        total += P.job_cost(secs, j.flavor)
    return total


def _ledger_timeout(job_id: str) -> float | None:
    if not LEDGER.is_file():
        return None
    for line in LEDGER.read_text().splitlines():
        entry = json.loads(line)
        if entry.get("job") == job_id:
            return float(entry["timeout_s"])
    return None


def inputs_revision(hf) -> str:
    return hf.dataset_info(P.INPUTS_REPO).sha


def cmd_stage(args) -> None:
    from huggingface_hub import CommitOperationAdd

    hf = api()
    hf.create_repo(P.INPUTS_REPO, repo_type="dataset", private=True, exist_ok=True)
    ops = []
    with tempfile.TemporaryDirectory() as tmp:
        if args.halo_checkout:
            sha = subprocess.run(["git", "-C", args.halo_checkout, "rev-parse", args.branch], check=True,
                                 capture_output=True, text=True).stdout.strip()
            bundle = Path(tmp) / f"halo-{args.branch}-{sha[:12]}.tar.gz"
            if args.scout_repo:
                # Halo's tree with the competition repo's scout/ laid over it (the v9 eval code, Halo's scripts)
                ssha = subprocess.run(["git", "-C", args.scout_repo, "rev-parse", args.scout_ref], check=True,
                                      capture_output=True, text=True).stdout.strip()
                bundle = Path(tmp) / f"halo-{args.branch}-{sha[:12]}-scout-{ssha[:12]}.tar.gz"
                for repo, ref, name in ((args.halo_checkout, sha, "halo.tar"), (args.scout_repo, ssha, "scout.tar")):
                    subprocess.run(["git", "-C", repo, "archive", "--format=tar", "-o", str(Path(tmp) / name), ref],
                                   check=True)
                P.overlay_bundle(Path(tmp) / "halo.tar", Path(tmp) / "scout.tar", "scout/", bundle)
            else:
                subprocess.run(["git", "-C", args.halo_checkout, "archive", "--format=tar.gz", "-o", str(bundle),
                                sha], check=True)
            existing = [p for p in hf.list_repo_files(P.INPUTS_REPO, repo_type="dataset") if p.startswith("code/")]
            from huggingface_hub import CommitOperationDelete

            ops += [CommitOperationDelete(p) for p in existing if p != f"code/{bundle.name}"]
            ops.append(CommitOperationAdd(f"code/{bundle.name}", str(bundle)))
            print(f"code bundle {bundle.name} ({bundle.stat().st_size / 1e6:.1f} MB) from {args.branch} {sha}")
        for name in ("plan.py", "entry.py"):
            ops.append(CommitOperationAdd(f"hfjobs/{name}", str(HERE / name)))
        for cfg in args.config:
            ops.append(CommitOperationAdd(f"configs/{Path(cfg).name}", cfg))
        for rows in args.rows:
            ops.append(CommitOperationAdd(f"data/{Path(rows).name}", rows))
        info = hf.create_commit(P.INPUTS_REPO, repo_type="dataset", operations=ops,
                                commit_message=args.message or "stage inputs")
        print(f"inputs commit {info.oid}")
        if args.devpack:
            hf.upload_folder(repo_id=P.INPUTS_REPO, repo_type="dataset", folder_path=args.devpack,
                             path_in_repo="devpack", commit_message="dev pack")
        for spec in args.pack:
            name, _, folder = spec.partition("=")
            hf.upload_folder(repo_id=P.INPUTS_REPO, repo_type="dataset", folder_path=folder, path_in_repo=name,
                             commit_message=f"pack {name}")
    print(f"inputs revision now {inputs_revision(hf)}")


def launch(hf, args, entry_args: list[str], name: str) -> None:
    timeout_s = P.parse_timeout(args.timeout)
    already = committed(hf)
    P.check_budget(already, timeout_s, args.flavor, args.budget)
    rev = args.inputs_revision or inputs_revision(hf)
    command = P.bootstrap_command(rev, entry_args)
    job = hf.run_job(image=P.image_for(args.flavor), command=command, secrets=secrets(), flavor=args.flavor,
                     timeout=int(timeout_s), labels={**LABEL, "name": P.REPO_PREFIX + name})
    entry = {"job": job.id, "name": name, "flavor": args.flavor, "timeout_s": timeout_s, "inputs_revision": rev,
             "args": entry_args, "launched": datetime.now(timezone.utc).isoformat(), "committed_before": round(already, 2)}
    ledger_add(entry)
    print(json.dumps({k: entry[k] for k in ("job", "name", "flavor", "timeout_s", "inputs_revision")}))
    print(f"committed before this job (spent + running jobs' timeouts) {already:.2f} USD; "
          f"worst case of this job {P.job_cost(timeout_s, args.flavor):.2f} USD")


def cmd_train(args) -> None:
    hf = api()
    P.parse_overrides(args.overrides)  # fail here, not in the job
    entry_args = ["train", "--run", args.run, "--config", args.config, "--rows", args.rows]
    if args.overrides:  # Jobs refuse an empty argument in the command
        entry_args += ["--overrides", args.overrides]
    if args.resume:
        entry_args.append("--resume")
    if args.merge_adapter:
        entry_args += ["--merge-adapter", args.merge_adapter]
    launch(hf, args, entry_args, f"train-{args.run}")


def cmd_run(args) -> None:
    hf = api()
    entry_args = ["run"]
    if args.overlay_halo:
        entry_args.append("--overlay-halo")
    for d in args.inputs_dir:
        entry_args += ["--inputs-dir", d]
    for a in args.adapter:
        entry_args += ["--adapter", a]
    for s in args.step:
        if "::" not in s:
            raise SystemExit(f"--step {s!r} is not name::command")
        entry_args += ["--step", s]
    launch(hf, args, entry_args, f"run-{args.name}")


def cmd_status(args) -> None:
    hf = api()
    total = 0.0
    for j in sorted(our_jobs(hf), key=lambda j: j.created_at):
        secs = job_seconds(j)
        cost = P.job_cost(secs, j.flavor) if j.flavor in P.PRICE_PER_HOUR else float("nan")
        total += 0 if cost != cost else cost
        print(f"{j.id} {j.status.stage:10s} {j.flavor:10s} {secs / 60:7.1f} min {cost:7.2f} USD  "
              f"{(j.labels or {}).get('name', '')}")
    print(f"total {total:.2f} USD")


def cmd_logs(args) -> None:
    hf = api()
    lines = list(hf.fetch_job_logs(job_id=args.job))
    for line in lines[-args.tail:]:
        print(line.rstrip("\n"))


def cmd_cancel(args) -> None:
    api().cancel_job(job_id=args.job)
    # The Jobs API keeps no end time for a cancelled job; job_seconds reads this one.
    ledger_add({"cancelled": args.job, "at": datetime.now(timezone.utc).isoformat()})
    print(f"cancel requested for {args.job}")


def _ledger_cancel_time(job_id: str):
    if not LEDGER.is_file():
        return None
    for line in LEDGER.read_text().splitlines():
        entry = json.loads(line)
        if entry.get("cancelled") == job_id:
            return datetime.fromisoformat(entry["at"])
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    st = sub.add_parser("stage")
    st.add_argument("--halo-checkout")
    st.add_argument("--branch", default="scout-ft-mistral")
    st.add_argument("--config", action="append", default=[])
    st.add_argument("--rows", action="append", default=[])
    st.add_argument("--devpack")
    st.add_argument("--pack", action="append", default=[], help="NAME=DIR: upload DIR as inputs folder NAME")
    st.add_argument("--scout-repo", help="competition repo whose scout/ is laid over the Halo bundle")
    st.add_argument("--scout-ref", default="HEAD")
    st.add_argument("--message")
    for name in ("train", "run"):
        p = sub.add_parser(name)
        p.add_argument("--flavor", default="h200")
        p.add_argument("--timeout", required=True)
        p.add_argument("--budget", type=float, default=DEFAULT_BUDGET)
        p.add_argument("--inputs-revision")
    tr = sub.choices["train"]
    tr.add_argument("--run", required=True)
    tr.add_argument("--config", required=True)
    tr.add_argument("--rows", required=True)
    tr.add_argument("--overrides", default="")
    tr.add_argument("--resume", action="store_true")
    tr.add_argument("--merge-adapter", help="name=repo[:subfolder]: merged into the base inside the job")
    rn = sub.choices["run"]
    rn.add_argument("--name", required=True)
    rn.add_argument("--inputs-dir", action="append", default=[])
    rn.add_argument("--adapter", action="append", default=[])
    rn.add_argument("--step", action="append", default=[])
    rn.add_argument("--overlay-halo", action="store_true")
    sub.add_parser("status")
    lg = sub.add_parser("logs")
    lg.add_argument("job")
    lg.add_argument("--tail", type=int, default=80)
    cn = sub.add_parser("cancel")
    cn.add_argument("job")
    args = ap.parse_args()
    {"stage": cmd_stage, "train": cmd_train, "run": cmd_run, "status": cmd_status, "logs": cmd_logs,
     "cancel": cmd_cancel}[args.cmd](args)


if __name__ == "__main__":
    main()
