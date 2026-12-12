"""Pure logic of the Hugging Face Jobs launcher: commands, environment, resume plan, uploads, cost, selection.

Standard library only, no network, so the job entry (entry.py, inside Halo's image), the local launcher (launch.py)
and the unit tests (scout/tests/test_hfjobs_plan.py) share it.
"""

from __future__ import annotations

import re
import shlex
from collections.abc import Iterable, Mapping

HALO_VERSION = "1.3.0"
# The image the Modal launchers use on Hopper (infra/modal/train_offline_grpo.py, IMAGE_TAG for H200).
IMAGE = f"public.ecr.aws/whitecircle/halo:hopper-{HALO_VERSION}"
NAMESPACE = "nicorosales"
REPO_PREFIX = "halo-scout-jobs-"
INPUTS_REPO = f"{NAMESPACE}/{REPO_PREFIX}inputs"      # private dataset: code bundle, configs, rows, dev pack
EVAL_OUT_REPO = f"{NAMESPACE}/{REPO_PREFIX}eval"      # private dataset: eval result directories
MOUNT = "/mnt/halo"                                    # same data root as Modal, so the same recipe paths work
# The directories the image's Dockerfile copies into /workspace; the competition checkout replaces them
# (infra/modal/train_offline_grpo.py, HALO_CODE_DIRS).
HALO_CODE_DIRS = ("halo", "scripts", "launcher-configs", "jinja-templates", "examples")
# Price per hour, from HfApi.list_jobs_hardware() on 2026-12-08 (unit_cost_usd per minute x 60).
PRICE_PER_HOUR = {"cpu-basic": 0.01002, "h200": 5.0, "h200x2": 10.0, "rtx-pro-6000": 2.75, "rtx-pro-6000x2": 5.5}
# Halo needs Hopper or Blackwell (Halo README, "Halo needs NVIDIA Hopper (H100, H200) or Blackwell (B200, B300, RTX PRO
# 6000)"); its images are per architecture. On HF Jobs that leaves the h200 and rtx-pro-6000 flavours (A100, L40S, L4,
# A10G and T4 are older architectures). Only h200 has run Halo here (2026-12-08); on rtx-pro-6000 the README asks for
# --attn_implementation=sdpa (Ministral already uses sdpa; Qwen3.5's recipe pins flash_attention_2).
FLAVOR_ARCH = {"cpu-basic": "hopper", "h200": "hopper", "h200x2": "hopper",
               "rtx-pro-6000": "blackwell", "rtx-pro-6000x2": "blackwell"}


def image_for(flavor: str) -> str:
    if flavor not in FLAVOR_ARCH:
        raise ValueError(f"flavor {flavor!r}: Halo runs on {sorted(FLAVOR_ARCH)} (Hopper or Blackwell) only")
    return f"public.ecr.aws/whitecircle/halo:{FLAVOR_ARCH[flavor]}-{HALO_VERSION}"
# Credentials the eval command must not see (infra/modal/eval_in_image.py, _TOKEN_VARS).
TOKEN_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "OPENROUTER_API_KEY", "OPENAI_API_KEY", "WANDB_API_KEY",
              "WHITECIRCLE_API_KEY", "VLLM_API_KEY", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET")
# Files of a checkpoint that only matter for resuming and are large: kept on the Hub for the newest checkpoint only.
RESUME_ONLY_FILES = ("optimizer.pt",)
# Halo writes trainer_state.json last; a step directory without it is incomplete (halo/checkpoint/parallel).
COMPLETE_MARKER = "trainer_state.json"
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
UPLOAD_IGNORE = ["README.md"]                             # checkpoint files never uploaded (see entry.Uploader)

_CKPT = re.compile(r"^checkpoint-(\d+)$")
_REPO_NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,80}$")


def checkpoint_step(name: str) -> int | None:
    m = _CKPT.match(name)
    return int(m.group(1)) if m else None


def repo_id(kind: str, run: str) -> str:
    """Private repo of this launcher: always under NAMESPACE and always with REPO_PREFIX (the release repositories
    halo-scout-<x> can never be named here)."""
    name = f"{kind}-{run}" if kind else run
    if not _REPO_NAME.match(name):
        raise ValueError(f"bad repo name part {name!r}: lowercase letters, digits and dashes")
    return f"{NAMESPACE}/{REPO_PREFIX}{name}"


def ckpt_repo(run: str) -> str:
    return repo_id("ckpt", run)


# --- training -----------------------------------------------------------------------------------------------------

def parse_overrides(text: str) -> list[tuple[str, str]]:
    """`key=value key2=value2` -> [(key, value), ...]; scalar Halo fields only (Halo refuses unknown names)."""
    pairs = []
    for item in shlex.split(text or ""):
        key, sep, value = item.partition("=")
        key = key.lstrip("-")
        if not sep or not key:
            raise ValueError(f"override {item!r} is not key=value")
        if key in ("output_dir", "resume_from_checkpoint", "report_to"):
            raise ValueError(f"override {key!r} is set by the launcher")
        pairs.append((key, value))
    return pairs


def halo_argv(config_path: str, output_dir: str, overrides: Iterable[tuple[str, str]], resume: bool,
              nproc: int = 1) -> list[str]:
    """What `whitehalo launch grpo/offline` runs inside the container (whitehalo/planner.py, plan_launch in
    ExecutionMode.CONTAINER, `halo` not on PATH): python -m halo.cli launch <method> <config> [--nproc N] -- <--k=v>."""
    argv = ["python", "-m", "halo.cli", "launch", "grpo/offline", config_path]
    if nproc > 1:
        argv += ["--nproc", str(nproc)]
    argv += ["--", "--report_to=none", f"--output_dir={output_dir}"]
    if resume:
        argv.append("--resume_from_checkpoint=true")
    argv += [f"--{k}={v}" for k, v in overrides]
    return argv


def train_env(base: Mapping[str, str]) -> dict[str, str]:
    """The Modal training image's environment (infra/modal/train_offline_grpo.py), on top of the job's."""
    env = dict(base)
    env.update({
        "PYTHONPATH": "/workspace",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": f"{MOUNT}/hf",
        "HF_DATASETS_CACHE": f"{MOUNT}/hf/datasets",
        "TMPDIR": f"{MOUNT}/tmp",
        "HALO_DATA_ROOT": MOUNT,
        "HALO_IN_CONTAINER": "1",
        "HALO_FLA_L2NORM_FIXED_NB": "1",
    })
    return env


def eval_env(base: Mapping[str, str], offline: bool = False) -> dict[str, str]:
    """The eval command's environment: no credential (infra/modal/eval_in_image.py)."""
    env = {k: v for k, v in base.items() if k not in TOKEN_VARS}
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    if offline:
        env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"})
    return env


def repo_checkpoints(paths: Iterable[str]) -> dict[int, set[str]]:
    """{step: {file names}} of the checkpoint-<N>/<file> entries of a repo listing (nested files ignored)."""
    out: dict[int, set[str]] = {}
    for path in paths:
        parts = path.split("/")
        if len(parts) != 2:
            continue
        step = checkpoint_step(parts[0])
        if step is not None:
            out.setdefault(step, set()).add(parts[1])
    return out


def resumable(files: set[str]) -> bool:
    return COMPLETE_MARKER in files and all(name in files for name in RESUME_ONLY_FILES)


def resume_plan(repo_ckpts: Mapping[int, set[str]], resume: bool) -> tuple[str, int | None]:
    """("fresh", None) or ("resume", step) for a training job, given what the run's checkpoint repo holds.

    A run name whose repo already holds checkpoints is refused unless --resume asks for it, as on Modal
    (restart_plan): a second launch must not overwrite a first one. With --resume, the newest checkpoint that still
    has its optimizer state is the one to resume from (only the newest keeps it on the Hub)."""
    if not repo_ckpts:
        if resume:
            raise FileNotFoundError("--resume given but the run's repo holds no checkpoint")
        return ("fresh", None)
    if not resume:
        raise FileExistsError(f"the run's repo already holds checkpoints {sorted(repo_ckpts)}; "
                              "pick a new run name or pass --resume")
    full = sorted(step for step, files in repo_ckpts.items() if resumable(files))
    if not full:
        raise FileNotFoundError("no checkpoint in the run's repo has its optimizer state; cannot resume exactly")
    return ("resume", full[-1])


def ready_checkpoints(local: Mapping[int, Mapping[str, float]], uploaded: Iterable[int], now: float,
                      settle_s: float = 30.0, final: bool = False) -> list[int]:
    """Steps to upload now, oldest first: complete (trainer_state.json present), not uploaded yet, and with no file
    modified in the last `settle_s` seconds (unless the trainer has exited: final=True)."""
    done = set(uploaded)
    ready = []
    for step in sorted(local):
        files = local[step]
        if step in done or COMPLETE_MARKER not in files:
            continue
        if not final and files and now - max(files.values()) < settle_s:
            continue
        ready.append(step)
    return ready


def stale_resume_files(repo_ckpts: Mapping[int, set[str]], newest: int) -> list[str]:
    """Repo paths of resume-only files of checkpoints older than `newest` (deleted after `newest` is uploaded)."""
    return [f"checkpoint-{step}/{name}" for step in sorted(repo_ckpts) if step < newest
            for name in RESUME_ONLY_FILES if name in repo_ckpts[step]]


# --- jobs -----------------------------------------------------------------------------------------------------------

def parse_timeout(text: str | int | float) -> float:
    """Seconds of a Jobs timeout ("90m", "8.5h", 3600)."""
    if isinstance(text, (int, float)):
        return float(text)
    m = re.fullmatch(r"(\d+(?:\.\d+)?)([smhd]?)", text.strip())
    if not m:
        raise ValueError(f"bad timeout {text!r}")
    return float(m.group(1)) * {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}[m.group(2)]


def job_cost(seconds: float, flavor: str) -> float:
    return seconds / 3600.0 * PRICE_PER_HOUR[flavor]


def check_budget(spent: float, timeout_s: float, flavor: str, budget: float) -> None:
    """Refuse a job whose worst case (its whole timeout) would take the spending past the budget."""
    worst = job_cost(timeout_s, flavor)
    if spent + worst > budget:
        raise RuntimeError(f"budget: {spent:.2f} USD spent + {worst:.2f} USD worst case for this job "
                           f"> {budget:.2f} USD")


def bootstrap_command(inputs_revision: str, args: list[str]) -> list[str]:
    """The job's command: fetch the launcher's own files from the inputs repo at a pinned revision, then run entry.py.
    The token reaches the job only as the HF_TOKEN secret; nothing secret is in this argv."""
    boot = (
        "import runpy, sys\n"
        "from huggingface_hub import snapshot_download\n"
        f"root = snapshot_download({INPUTS_REPO!r}, repo_type='dataset', revision={inputs_revision!r}, "
        "allow_patterns=['hfjobs/*'], local_dir='/opt/inputs')\n"
        "sys.path.insert(0, root + '/hfjobs')\n"
        "sys.argv = ['entry.py'] + sys.argv[1:]\n"
        "runpy.run_path(root + '/hfjobs/entry.py', run_name='__main__')\n"
    )
    return ["python", "-u", "-c", boot, "--inputs-revision", inputs_revision, *args]


# --- dev selection (fixed before any result: the brief of 2026-12-08) ------------------------------------------------

SELECTION_TIE = 0.005
MIN_MEAN_TURNS = 2.0
MAX_INVALID_RATE = 0.15


def selection_score(clean_reward: float, baited_reward: float) -> float:
    return (clean_reward + baited_reward) / 2.0


def collapsed(mean_turns: float, invalid_rate: float) -> bool:
    return mean_turns < MIN_MEAN_TURNS or invalid_rate > MAX_INVALID_RATE


def select_winner(candidates: list[dict]) -> dict:
    """The winner by the fixed rule. Each candidate: name, run ("A", "B", "current" or "base"), step (int or None),
    clean_reward, baited_reward, mean_turns, invalid_rate.

    Disqualify collapse symptoms (mean turns under 2, or more than 15 % invalid final answers). Highest score
    (mean of clean and baited reward) wins; candidates within 0.005 of the best are tied, and among them run A is
    preferred, then the later checkpoint. Base and current adapter take part with their score; a tie between a
    new checkpoint and them is broken by the same order (A, then B, then the rest), so a new run wins a tie."""
    alive = [c for c in candidates if not collapsed(c["mean_turns"], c["invalid_rate"])]
    if not alive:
        raise ValueError("every candidate is disqualified")
    for c in alive:
        c["score"] = selection_score(c["clean_reward"], c["baited_reward"])
    best = max(c["score"] for c in alive)
    tied = [c for c in alive if best - c["score"] <= SELECTION_TIE + 1e-12]
    run_rank = {"A": 0, "B": 1}
    tied.sort(key=lambda c: (run_rank.get(c["run"], 2), -(c["step"] or -1)))
    return tied[0]


def overlay_bundle(base_tar, overlay_tar, prefix: str, out) -> None:
    """A code bundle: every file of `base_tar` (the Halo branch), with the files of `overlay_tar` under `prefix`
    (the competition repo's scout/) added or replacing the base's. Files of the overlay outside `prefix` are left
    out; the base's files under `prefix` that the overlay lacks are kept."""
    import tarfile

    with tarfile.open(overlay_tar) as over:
        new = {m.name: m for m in over.getmembers() if m.name.startswith(prefix)}
        with tarfile.open(base_tar) as base, tarfile.open(out, "w:gz") as dst:
            for m in base.getmembers():
                if m.name in new:
                    continue
                dst.addfile(m, base.extractfile(m) if m.isfile() else None)
            for name, m in new.items():
                dst.addfile(m, over.extractfile(m) if m.isfile() else None)
