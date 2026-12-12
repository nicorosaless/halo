"""Entry of a Hugging Face job inside Halo's image (public.ecr.aws/whitecircle/halo:hopper-1.3.0).

The job's command (plan.bootstrap_command) downloads this folder from the private inputs repo at a pinned revision
and runs it. Two modes:

  train  Lay Halo's competition-branch code over the image's /workspace (as infra/modal/train_offline_grpo.py
         does), fetch the config and the rows to the paths the recipe names (/mnt/halo/...), run
         `python -m halo.cli launch grpo/offline` (what whitehalo runs in a container), and upload each checkpoint
         to the run's private repo as soon as it is complete: adapter, trainer state and optimizer state, the
         optimizer state of older checkpoints then deleted from the repo. --resume restarts from the newest
         checkpoint in the repo.
  run    Fetch the code bundle, the eval pack and adapters from the Hub, then run commands one after another in the
         code directory with no credential in their environment (as infra/modal/eval_in_image.py does), uploading
         each command's output directory to the private eval repo when it ends. A step whose directory already
         holds `_done.json` in the repo is skipped, so a rerun of the same job resumes.

HF_TOKEN reaches this process as a Jobs secret. It is never printed, and the commands run with it removed.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan as P  # noqa: E402

from huggingface_hub import HfApi, CommitOperationDelete, snapshot_download  # noqa: E402

CODE_DIR = Path("/opt/code")


def log(msg: str) -> None:
    print(f"[hfjobs] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def fetch_inputs(revision: str, patterns: list[str]) -> Path:
    root = snapshot_download(P.INPUTS_REPO, repo_type="dataset", revision=revision, allow_patterns=patterns,
                             local_dir="/opt/inputs")
    return Path(root)


def extract_code(inputs: Path) -> Path:
    bundles = sorted((inputs / "code").glob("*.tar.gz"))
    if len(bundles) != 1:
        raise SystemExit(f"expected one code bundle in code/, found {[b.name for b in bundles]}")
    CODE_DIR.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundles[0]) as tar:
        tar.extractall(CODE_DIR, filter="data")
    log(f"code bundle {bundles[0].name} -> {CODE_DIR}")
    return CODE_DIR


def overlay_workspace(code: Path) -> None:
    for name in P.HALO_CODE_DIRS:
        src = code / name
        if not src.is_dir():
            raise SystemExit(f"code bundle has no {name}/")
        shutil.copytree(src, Path("/workspace") / name, dirs_exist_ok=True)
    has_retype = Path("/workspace/halo/data/pipeline/map_column_types.py").is_file()
    log(f"halo code in /workspace: {'competition checkout' if has_retype else 'image release 1.3.0'}")


# --- train ----------------------------------------------------------------------------------------------------------

def local_checkpoints(output_dir: Path) -> dict[int, dict[str, float]]:
    out: dict[int, dict[str, float]] = {}
    if not output_dir.is_dir():
        return out
    for d in output_dir.iterdir():
        step = P.checkpoint_step(d.name)
        if step is None or not d.is_dir():
            continue
        out[step] = {f.name: f.stat().st_mtime for f in d.iterdir() if f.is_file()}
    return out


class Uploader:
    def __init__(self, api: HfApi, repo: str, output_dir: Path, uploaded: set[int], log_path: Path):
        self.api, self.repo, self.output_dir, self.uploaded = api, repo, output_dir, set(uploaded)
        self.log_path = log_path
        self.lock = threading.Lock()

    def pass_once(self, final: bool = False) -> None:
        with self.lock:
            for step in P.ready_checkpoints(local_checkpoints(self.output_dir), self.uploaded, time.time(),
                                            final=final):
                folder = self.output_dir / f"checkpoint-{step}"
                t0 = time.time()
                for attempt in range(5):
                    try:
                        # PEFT's README.md names the base by its local path, which the Hub refuses as metadata
                        # when the base is a merged folder (stage two); the card is not needed.
                        self.api.upload_folder(repo_id=self.repo, folder_path=str(folder),
                                               path_in_repo=folder.name, commit_message=f"checkpoint-{step}",
                                               ignore_patterns=P.UPLOAD_IGNORE)
                        break
                    except Exception as exc:  # transient Hub errors: retry, never kill training
                        log(f"upload of checkpoint-{step} failed ({exc!r}), attempt {attempt + 1}")
                        time.sleep(30 * (attempt + 1))
                else:
                    log(f"giving up on checkpoint-{step} for this pass")
                    continue
                self.uploaded.add(step)
                log(f"uploaded checkpoint-{step} in {time.time() - t0:.0f}s")
                try:
                    files = self.api.list_repo_files(self.repo)
                    stale = P.stale_resume_files(P.repo_checkpoints(files), step)
                    if stale:
                        self.api.create_commit(self.repo, operations=[CommitOperationDelete(p) for p in stale],
                                               commit_message=f"drop resume state older than checkpoint-{step}")
                        log(f"dropped {stale}")
                except Exception as exc:
                    log(f"pruning old resume state failed ({exc!r}); continuing")
            self.push_log()

    def push_log(self) -> None:
        try:
            self.api.upload_file(path_or_fileobj=str(self.log_path), path_in_repo="logs/train.log",
                                 repo_id=self.repo, commit_message="log")
        except Exception as exc:
            log(f"log upload failed ({exc!r})")


def cmd_train(args) -> int:
    api = HfApi()
    repo = P.ckpt_repo(args.run)
    api.create_repo(repo, private=True, exist_ok=True)
    existing = P.repo_checkpoints(api.list_repo_files(repo))
    mode, step = P.resume_plan(existing, args.resume)
    log(f"run {args.run} repo {repo}: plan {mode} {step or ''}")

    inputs = fetch_inputs(args.inputs_revision, ["code/*", f"configs/{args.config}", f"data/{args.rows}"])
    overlay_workspace(extract_code(inputs))
    for sub in ("hf", "hf/datasets", "tmp", "data", "configs", "checkpoints"):
        (Path(P.MOUNT) / sub).mkdir(parents=True, exist_ok=True)
    config_path = Path(P.MOUNT) / "configs" / args.config
    shutil.copyfile(inputs / "configs" / args.config, config_path)
    shutil.copyfile(inputs / "data" / args.rows, Path(P.MOUNT) / "data" / args.rows)
    output_dir = Path(P.MOUNT) / "checkpoints" / args.run
    output_dir.mkdir(parents=True, exist_ok=True)
    if mode == "resume":
        # Into a side directory first: local_dir leaves a .cache/ folder, which must not land in output_dir.
        side = Path("/opt/resume-dl")
        snapshot_download(repo, allow_patterns=[f"checkpoint-{step}/*"], local_dir=str(side))
        shutil.move(str(side / f"checkpoint-{step}"), str(output_dir / f"checkpoint-{step}"))
        log(f"downloaded checkpoint-{step} to resume")

    env = P.train_env(os.environ)
    env.pop("HF_TOKEN", None)  # the trainer needs none: the model is public and report_to is none
    if args.merge_adapter:
        merge_into_base(args.merge_adapter, env)

    argv = P.halo_argv(str(config_path), str(output_dir), P.parse_overrides(args.overrides), mode == "resume")
    log("$ " + shlex.join(argv))
    log_path = Path("/opt/train.log")
    uploader = Uploader(api, repo, output_dir, set(existing), log_path)
    api.upload_file(path_or_fileobj=str(config_path), path_in_repo="scout_config.yaml", repo_id=repo,
                    commit_message="config of the run")
    stop = threading.Event()

    def loop():
        while not stop.wait(args.upload_every):
            try:
                uploader.pass_once()
            except Exception as exc:
                log(f"upload pass failed ({exc!r})")

    t = threading.Thread(target=loop, daemon=True)
    t.start()
    t0 = time.time()
    with open(log_path, "w") as logf:
        proc = subprocess.Popen(argv, cwd="/workspace", env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1)
        for line in proc.stdout:
            sys.stdout.write(line)
            logf.write(line)
        rc = proc.wait()
    stop.set()
    log(f"grpo/offline exited with {rc} after {time.time() - t0:.0f}s")
    uploader.pass_once(final=True)
    log(f"uploaded checkpoints: {sorted(uploader.uploaded)}")
    return rc


def merge_into_base(spec: str, env: dict) -> Path:
    """Fold an adapter (name=repo[:subfolder][@revision]) into its base with Halo's own merge script, on job-local
    disk at /mnt/halo/merged/<name>, the path a stage-two config names as model_name_or_path. Nothing of it is
    uploaded."""
    name, src = fetch_adapter(spec)
    out = Path(P.MOUNT) / "merged" / name
    argv = ["python", "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", str(src), "--output_dir",
            str(out)]
    t0 = time.time()
    # --streaming first (base dtypes and key spelling kept, no model loaded); the in-memory merge if it refuses
    for extra in (["--streaming"], []):
        log("$ " + shlex.join(argv + extra))
        rc = subprocess.run(argv + extra, cwd="/workspace", env=env, check=False).returncode
        if rc == 0:
            log(f"merge mode: {'streaming' if extra else 'in memory'}")
            break
        log(f"merge {'--streaming ' if extra else ''}exited with {rc}")
        shutil.rmtree(out, ignore_errors=True)
    else:
        raise SystemExit("merge of the shipped adapter failed")
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    log(f"merged {name} into its base at {out} in {time.time() - t0:.0f}s ({size / 1e9:.1f} GB)")
    subprocess.run(["df", "-h", P.MOUNT, "/opt"], check=False)
    return out


# --- run (eval) -------------------------------------------------------------------------------------------------------

def fetch_adapter(spec: str) -> tuple[str, Path]:
    """name=repo_id[:subfolder][@revision] -> (name, local dir with the adapter files only)."""
    name, _, ref = spec.partition("=")
    ref, _, revision = ref.partition("@")
    repo, _, sub = ref.partition(":")
    patterns = [f"{sub}/{f}" if sub else f for f in P.ADAPTER_FILES]
    root = Path(snapshot_download(repo, allow_patterns=patterns, revision=revision or None,
                                  local_dir=f"/opt/adapters-dl/{name}"))
    src = root / sub if sub else root
    missing = [f for f in P.ADAPTER_FILES if not (src / f).is_file()]
    if missing:
        raise SystemExit(f"adapter {spec}: missing {missing}")
    log(f"adapter {name} <- {repo}{':' + sub if sub else ''}")
    return name, src


def cmd_run(args) -> int:
    api = HfApi()
    api.create_repo(P.EVAL_OUT_REPO, repo_type="dataset", private=True, exist_ok=True)
    done_steps = {p.split("/")[0] for p in api.list_repo_files(P.EVAL_OUT_REPO, repo_type="dataset")
                  if p.endswith("/_done.json")}
    patterns = ["code/*"] + [f"{p}/**" for p in args.inputs_dir]
    inputs = fetch_inputs(args.inputs_revision, patterns)
    code = extract_code(inputs)
    if args.overlay_halo:  # steps may then run Halo's scripts from /workspace (the merge for a stage-two check)
        overlay_workspace(code)
    for spec in args.adapter:
        name, src = fetch_adapter(spec)
        dest = Path("/opt/adapters") / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(src, dest)
    env = P.eval_env(os.environ)
    failures = 0
    for step in args.step:
        out_name, sep, command = step.partition("::")
        if not sep:
            raise SystemExit(f"--step {step!r} is not name::command")
        if out_name in done_steps:
            log(f"{out_name}: already in {P.EVAL_OUT_REPO}, skipped")
            continue
        out_dir = Path("/opt/out") / out_name
        argv = shlex.split(command.replace("{out}", str(out_dir)).replace("{inputs}", str(inputs)))
        log(f"{out_name}: $ {shlex.join(argv)}")
        t0 = time.time()
        rc = subprocess.run(argv, cwd=code, env=env, check=False).returncode
        seconds = time.time() - t0
        log(f"{out_name}: exited with {rc} after {seconds:.0f}s")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "_done.json").write_text(json.dumps({"returncode": rc, "seconds": round(seconds, 1),
                                                        "command": argv}, indent=1))
        if rc != 0:
            failures += 1
            (out_dir / "_done.json").rename(out_dir / "_failed.json")
        for attempt in range(5):
            try:
                api.upload_folder(repo_id=P.EVAL_OUT_REPO, repo_type="dataset", folder_path=str(out_dir),
                                  path_in_repo=out_name, commit_message=out_name)
                break
            except Exception as exc:
                log(f"upload of {out_name} failed ({exc!r}), attempt {attempt + 1}")
                time.sleep(30 * (attempt + 1))
    return 1 if failures else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs-revision", required=True)
    sub = ap.add_subparsers(dest="mode", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--run", required=True)
    tr.add_argument("--config", required=True)
    tr.add_argument("--rows", required=True)
    tr.add_argument("--overrides", default="")
    tr.add_argument("--resume", action="store_true")
    tr.add_argument("--upload-every", type=float, default=60.0)
    tr.add_argument("--merge-adapter", help="name=repo[:subfolder]: merged into the base at /mnt/halo/merged/<name>")
    rn = sub.add_parser("run")
    rn.add_argument("--inputs-dir", action="append", default=[], help="inputs repo folder to fetch (e.g. devpack)")
    rn.add_argument("--adapter", action="append", default=[], help="name=repo[:subfolder][@revision]")
    rn.add_argument("--step", action="append", default=[], help="outname::command ({out}, {inputs} expand)")
    rn.add_argument("--overlay-halo", action="store_true", help="lay the bundle's Halo code over /workspace")
    args = ap.parse_args()
    log(f"mode {args.mode}, inputs revision {args.inputs_revision}")
    return cmd_train(args) if args.mode == "train" else cmd_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
