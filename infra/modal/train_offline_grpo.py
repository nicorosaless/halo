"""Modal app: offline GRPO with Halo 1.3.0 (`grpo/offline` through `whitehalo`) inside Halo's training image.

The config and the dataset live on the `scout-halo` Volume (infra/modal/upload.py puts them there). Checkpoints go
to /mnt/halo/checkpoints/<run-name> on the same Volume. This repo is mounted read-only at /root/scout-repo, so a
config can name a file of it, such as gpt-oss's chat template
/root/scout-repo/scout/chat/templates/gpt-oss-harmony-scout.jinja. Pattern: human-docs/modal.md "SFT on one B200 with
whitehalo" and "Your own dataset with InlineConfig".

Deploy-time settings come from environment variables read on your machine and baked into the image's environment,
so the container re-imports this file with the same values:

    SCOUT_TRAIN_GPU            Modal GPU spec, default "H200". "B200" for gpt-oss (FA4 carries its live sinks),
                               "H200:2" for the Ministral full fine-tune, "B200:8" for the gpt-oss full fine-tune.
    SCOUT_TRAIN_TIMEOUT_HOURS  Hard limit of the function, default 6 (Modal kills the container at it).
    SCOUT_TRAIN_COMMIT_MINUTES Background Volume commit period while training, default 10.

Run (never without the RUNBOOK's checks first; this costs money):

    SCOUT_TRAIN_GPU=B200 modal run --detach infra/modal/train_offline_grpo.py \
        --config gptoss-20b-lora-smoke.yaml --run-name smoke-gptoss-lora

`--method sft` runs Halo's SFT script (scripts/training/sft.py) instead of offline GRPO, for the v7 SFT arm
(infra/modal/configs/v7-*-sft.yaml). `--nproc` defaults to the GPU count of SCOUT_TRAIN_GPU. `--overrides` takes extra `key=value` pairs separated by
spaces, passed to Halo as `--key=value` (scalar fields only; Halo refuses unknown names).
"""

from __future__ import annotations

import os
import shlex
import threading
from pathlib import Path

import modal

HALO_VERSION = "1.3.0"
VOLUME_NAME = "scout-halo"
MOUNT = "/mnt/halo"
REPO_IN_IMAGE = "/root/scout-repo"  # same mount point as eval_in_image.py; validate_configs.py maps it back
# Locally this file is <repo>/infra/modal/<name>.py. Inside the container Modal imports it from /root/<name>.py,
# where parents[2] does not exist, and the repo is the mount at REPO_IN_IMAGE.
_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if _HERE.parent.name == "modal" and len(_HERE.parents) > 2 else Path(REPO_IN_IMAGE)

GPU = os.environ.get("SCOUT_TRAIN_GPU", "H200")
TIMEOUT_HOURS = float(os.environ.get("SCOUT_TRAIN_TIMEOUT_HOURS", "6"))
COMMIT_MINUTES = float(os.environ.get("SCOUT_TRAIN_COMMIT_MINUTES", "10"))


def gpu_kind_and_count(spec: str) -> tuple[str, int]:
    kind, _, count = spec.partition(":")
    return kind.upper(), int(count or 1)


GPU_KIND, GPU_COUNT = gpu_kind_and_count(GPU)
if GPU_KIND not in {"H100", "H200", "B200"}:
    # human-docs/modal.md lists these three with a Halo image each.
    raise ValueError(f"SCOUT_TRAIN_GPU={GPU!r}: use H100, H200 or B200 (optionally ':N')")
# human-docs/modal.md "Modal GPUs and Halo images".
ARCH = "blackwell" if GPU_KIND == "B200" else "hopper"
IMAGE_TAG = f"public.ecr.aws/whitecircle/halo:{ARCH}-{HALO_VERSION}"

# The image's own /workspace is Halo 1.3.0 as released. The competition branch carries later fixes (for one, the
# retyping of List(Json) message columns in halo/data/pipeline/map_column_types.py, without which a rendered prompt
# is stored as its characters), and `whitehalo launch` run from a checkout mounts that checkout at /workspace, which
# is what the judges' rerun does. SCOUT_HALO_CHECKOUT names the checkout whose Halo code replaces the image's;
# set it to an empty string to train with the image's own code. By default it is this repository when it is itself a
# Halo checkout (the fork the project is staged into); otherwise SCOUT_HALO_CHECKOUT must be set.
_DEFAULT_HALO_CHECKOUT = str(REPO_ROOT) if (REPO_ROOT / "halo").is_dir() else None
HALO_CHECKOUT = os.environ.get("SCOUT_HALO_CHECKOUT", _DEFAULT_HALO_CHECKOUT)
# The directories the image's Dockerfile copies into /workspace.
HALO_CODE_DIRS = ("halo", "scripts", "launcher-configs", "jinja-templates", "examples")

image = (
    modal.Image.from_registry(IMAGE_TAG)
    .entrypoint([])  # drop the NGC entrypoint script (human-docs/modal.md "Volume and image settings")
    # whitehalo is the launcher the brief asks for. The typing_extensions/aiohttp pins in modal.md matter only on
    # the legacy Image Builder; the RUNBOOK sets MODAL_IMAGE_BUILDER_VERSION=2025.06.
    .run_commands(f"pip install 'whitehalo=={HALO_VERSION}'")
)
if modal.is_local() and HALO_CHECKOUT is None:
    raise RuntimeError(
        "this repository is not a Halo checkout: set SCOUT_HALO_CHECKOUT=<halo checkout> "
        "(competition branch), or to an empty string to train with the image's own code"
    )
if modal.is_local() and HALO_CHECKOUT:
    for _name in HALO_CODE_DIRS:
        _source = Path(HALO_CHECKOUT) / _name
        if not _source.is_dir():
            raise FileNotFoundError(f"SCOUT_HALO_CHECKOUT={HALO_CHECKOUT!r} has no {_name}/ directory")
        # copy=True: a layer of the image, laid over the released code before the container starts.
        image = image.add_local_dir(_source, f"/workspace/{_name}", copy=True, ignore=["**/__pycache__"])
image = (
    image.env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": f"{MOUNT}/hf",
            "HF_DATASETS_CACHE": f"{MOUNT}/hf/datasets",
            "TMPDIR": f"{MOUNT}/tmp",
            "HALO_DATA_ROOT": MOUNT,
            # Modal's sandbox may lack /.dockerenv; whitehalo must run Halo directly, not look for Docker
            # (human-docs/modal.md "SFT on one B200 with whitehalo").
            "HALO_IN_CONTAINER": "1",
            # Qwen3.5: one binary of fla's l2norm kernels for every row count, instead of a compile and an autotune
            # at each new 2,048-token bucket (agent-docs/models/qwen3_5.md). Seen without it on 2026-12-07: step 1
            # took 187 s and step 3 took 53 s against 13 s for the rest. No effect on other families.
            "HALO_FLA_L2NORM_FIXED_NB": "1",
            # Same values inside the container as on the machine that deployed the app.
            "SCOUT_TRAIN_GPU": GPU,
            "SCOUT_TRAIN_TIMEOUT_HOURS": str(TIMEOUT_HOURS),
            "SCOUT_TRAIN_COMMIT_MINUTES": str(COMMIT_MINUTES),
        }
    )
    # Mounted at container start (copy=False): config files that name repo files (the gpt-oss template) find them,
    # and editing the repo needs no image rebuild.
    .add_local_dir(
        REPO_ROOT,
        REPO_IN_IMAGE,
        copy=False,
        ignore=[".git", ".venv", ".venv-*", "**/__pycache__", ".secrets", "checkpoints", "outputs", "logs", "wandb"],
    )
)

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
app = modal.App("scout-train-offline-grpo")


def _periodic_commit(stop: threading.Event) -> None:
    """Commit the Volume every COMMIT_MINUTES so a timeout or a crash keeps the checkpoints written so far."""
    while not stop.wait(COMMIT_MINUTES * 60):
        try:
            volume.commit()
        except Exception as exc:  # a failed background commit must not kill the run; the final one retries
            print(f"[scout] background volume commit failed: {exc!r}", flush=True)


def restart_plan(output_dir: Path, run_record: Path, launch_id: str, resume: bool) -> str:
    """What to do with `output_dir` at container start: "fresh", "resume" or "clear".

    Modal restarts a preempted container with the same input (seen 2026-12-07: a run died 50 minutes in because the
    restart found its own checkpoints and was refused). `launch_id` is drawn once per `modal run`, on the launching
    machine, and kept in the run's record, so a restart of the same launch is told apart from a second launch with a
    reused name. A restart resumes from its last checkpoint; if it was stopped before the first checkpoint, the
    directory holds only its own logs and is cleared. A different launch on a non-empty directory is still refused
    unless --resume asks for it."""
    empty = not output_dir.exists() or not any(output_dir.iterdir())
    marker = run_record / "launch_id"
    same_launch = bool(launch_id) and marker.is_file() and marker.read_text().strip() == launch_id
    if empty:
        return "fresh"
    has_checkpoint = any(p.is_dir() and p.name.startswith("checkpoint-") for p in output_dir.iterdir())
    if resume or same_launch:
        if has_checkpoint:
            return "resume"
        if same_launch:
            return "clear"
        raise FileNotFoundError(f"{output_dir} has no checkpoint to resume from")
    raise FileExistsError(f"{output_dir} is not empty; pick a new --run-name or pass --resume")


@app.function(
    image=image,
    gpu=GPU,
    volumes={MOUNT: volume},
    # No secrets: both base models are public and report_to is none.
    timeout=int(TIMEOUT_HOURS * 3600),
    # Preemptible (Modal's default). nonpreemptible=True would triple the price.
    retries=0,
)
def train(
    config: str,
    run_name: str,
    nproc: int,
    overrides: str = "",
    resume: bool = False,
    launch_id: str = "",
    method: str = "grpo/offline",
) -> int:
    import shutil

    import whitehalo as wh

    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path(MOUNT) / subdir).mkdir(parents=True, exist_ok=True)

    config_path = Path(MOUNT) / "configs" / config
    if not config_path.is_file():
        raise FileNotFoundError(f"{config_path} is not on the Volume; run infra/modal/upload.py configs first")
    output_dir = Path(MOUNT) / "checkpoints" / run_name
    # Keep the exact config of the run, outside output_dir: Halo refuses to start in a non-empty output_dir
    # unless it resumes ("Output directory ... already exists and is not empty").
    run_record = Path(MOUNT) / "runs" / run_name
    plan = restart_plan(output_dir, run_record, launch_id, resume)
    print(f"[scout] start plan: {plan} (launch {launch_id or 'unnamed'})", flush=True)
    if plan == "clear":
        shutil.rmtree(output_dir)
    resume = plan == "resume"
    run_record.mkdir(parents=True, exist_ok=True)
    (run_record / "scout_config.yaml").write_text(config_path.read_text())
    if launch_id:
        (run_record / "launch_id").write_text(launch_id)
    volume.commit()

    halo_overrides = [
        wh.override("report_to", "none"),
        wh.override("output_dir", str(output_dir)),
    ]
    if resume:
        halo_overrides.append(wh.override("resume_from_checkpoint", "true"))
    for pair in shlex.split(overrides):
        key, sep, value = pair.partition("=")
        if not sep:
            raise ValueError(f"override {pair!r} is not key=value")
        halo_overrides.append(wh.override(key.lstrip("-"), value))

    print(f"[scout] image={IMAGE_TAG} gpu={GPU} nproc={nproc} config={config_path} out={output_dir}", flush=True)
    has_retype = Path("/workspace/halo/data/pipeline/map_column_types.py").is_file()
    print(
        f"[scout] halo code in /workspace: {'competition checkout' if has_retype else 'image release 1.3.0'}",
        flush=True,
    )
    print(f"[scout] overrides={[f'--{o.key}={o.value}' for o in halo_overrides]}", flush=True)

    os.chdir("/workspace")  # relative recipe paths (jinja-templates/...) resolve here
    stop = threading.Event()
    committer = threading.Thread(target=_periodic_commit, args=(stop,), daemon=True)
    committer.start()
    try:
        result = wh.launch(
            wh.LaunchRequest(
                method=wh.TrainingMethod(method),
                config=wh.config_file(config_path),
                nproc=nproc,
                overrides=tuple(halo_overrides),
            )
        )
    finally:
        stop.set()
        volume.commit()
    returncode = getattr(result, "returncode", 1)
    print(f"[scout] {method} exited with {returncode}", flush=True)
    return returncode


@app.local_entrypoint()
def main(
    config: str, run_name: str, nproc: int = 0, overrides: str = "", resume: bool = False, method: str = "grpo/offline"
) -> None:
    if method not in ("grpo/offline", "sft"):
        raise SystemExit(f"--method {method!r}: grpo/offline or sft")
    nproc = nproc or GPU_COUNT
    if nproc > GPU_COUNT:
        raise SystemExit(f"--nproc {nproc} exceeds the {GPU_COUNT} GPU(s) of SCOUT_TRAIN_GPU={GPU}")
    import uuid

    returncode = train.remote(
        config=config,
        run_name=run_name,
        nproc=nproc,
        overrides=overrides,
        resume=resume,
        launch_id=uuid.uuid4().hex,
        method=method,
    )
    if returncode != 0:
        raise SystemExit(returncode)
