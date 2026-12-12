"""Modal app: run one command inside Halo 1.3.0's public training image on a GPU, the way the judges will.

The rerun has no tokens and installs nothing (Halo's AGENTS.md, "The reproduce command"), so this function attaches
no Secret, installs no package and adds nothing to the image but our repo, mounted read-only at run time. The model weights come from the
`scout-halo` Volume's HF cache (upload.py prefetch) or from the Hub without a token.

    SCOUT_EVAL_GPU            Modal GPU spec, default "H200" (judges: H100, H200, B200, B300 or RTX 6000 PRO).
    SCOUT_EVAL_TIMEOUT_HOURS  Hard limit, default 2.
    SCOUT_EVAL_BLOCK_NETWORK  "1" blocks all network access for the container (rehearses a rerun with no Hub; the
                              model and the eval trees must already be on the Volume, with HF_HUB_OFFLINE=1).

Run (costs money; see the RUNBOOK):

    modal run infra/modal/eval_in_image.py --command "python -m scout.eval_judge --model ... --seed 0 \
        --eval-dir /mnt/halo/eval_pack --out /mnt/halo/eval/x"

The command runs with the repo root as working directory. Write outputs under /mnt/halo/eval/; the Volume is
committed when the command ends, whatever its exit code.
"""

from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path

import modal

HALO_VERSION = "1.3.0"
VOLUME_NAME = "scout-halo"
MOUNT = "/mnt/halo"
REPO_IN_IMAGE = "/root/scout-repo"
# Locally this file is <repo>/infra/modal/<name>.py. Inside the container Modal imports it from /root/<name>.py,
# where parents[2] does not exist, and the repo is the mount at REPO_IN_IMAGE.
_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if _HERE.parent.name == "modal" and len(_HERE.parents) > 2 else Path(REPO_IN_IMAGE)

GPU = os.environ.get("SCOUT_EVAL_GPU", "H200")
TIMEOUT_HOURS = float(os.environ.get("SCOUT_EVAL_TIMEOUT_HOURS", "2"))
BLOCK_NETWORK = os.environ.get("SCOUT_EVAL_BLOCK_NETWORK", "0") == "1"

GPU_KIND = GPU.partition(":")[0].upper()
if GPU_KIND not in {"H100", "H200", "B200"}:
    raise ValueError(f"SCOUT_EVAL_GPU={GPU!r}: use H100, H200 or B200 (optionally ':N')")
ARCH = "blackwell" if GPU_KIND == "B200" else "hopper"
IMAGE_TAG = f"public.ecr.aws/whitecircle/halo:{ARCH}-{HALO_VERSION}"

# Nothing the judges' image lacks: no pip install, no run_commands. The repo is mounted at container start
# (copy=False), so editing it needs no image rebuild.
image = (
    modal.Image.from_registry(IMAGE_TAG)
    .entrypoint([])
    .env(
        {
            "HF_HOME": f"{MOUNT}/hf",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "SCOUT_EVAL_GPU": GPU,
            "SCOUT_EVAL_TIMEOUT_HOURS": str(TIMEOUT_HOURS),
            "SCOUT_EVAL_BLOCK_NETWORK": "1" if BLOCK_NETWORK else "0",
        }
    )
    .add_local_dir(
        REPO_ROOT,
        REPO_IN_IMAGE,
        copy=False,
        ignore=[".git", ".venv", ".venv-*", "**/__pycache__", ".secrets", "checkpoints", "outputs", "logs", "wandb"],
    )
)

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
app = modal.App("scout-eval-in-image")

# Variables that would hand the command a credential the judges do not have.
_TOKEN_VARS = (
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "OPENROUTER_API_KEY",
    "OPENAI_API_KEY",
    "WANDB_API_KEY",
    "WHITECIRCLE_API_KEY",
    "VLLM_API_KEY",
)


@app.function(
    image=image,
    gpu=GPU,
    volumes={MOUNT: volume},
    secrets=[],  # deliberately none
    timeout=int(TIMEOUT_HOURS * 3600),
    block_network=BLOCK_NETWORK,
    retries=0,
)
def run(command: str, offline: bool = False) -> int:
    env = {key: value for key, value in os.environ.items() if key not in _TOKEN_VARS}
    if offline or BLOCK_NETWORK:
        env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"})
    (Path(MOUNT) / "eval").mkdir(parents=True, exist_ok=True)
    argv = shlex.split(command)
    print(f"[scout] image={IMAGE_TAG} gpu={GPU} offline={offline or BLOCK_NETWORK} cwd={REPO_IN_IMAGE}", flush=True)
    print(f"[scout] $ {shlex.join(argv)}", flush=True)
    try:
        returncode = subprocess.run(argv, cwd=REPO_IN_IMAGE, env=env, check=False).returncode
    finally:
        volume.commit()
    print(f"[scout] command exited with {returncode}", flush=True)
    return returncode


@app.local_entrypoint()
def main(command: str, offline: bool = False) -> None:
    returncode = run.remote(command=command, offline=offline)
    if returncode != 0:
        raise SystemExit(returncode)
