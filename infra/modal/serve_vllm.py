"""Modal app: an OpenAI-compatible vLLM server on Halo 1.3.0's vLLM image, for the scout loop on our machine.

The loop calls `/v1/completions` with text it rendered itself (no server-side chat template), first against the base
model and later against the trained adapter or checkpoint. Sources: human-docs/modal.md "Serving with vLLM",
human-docs/checkpoints.md "A LoRA adapter on vLLM", agent-docs/infrastructure/rollout-servers.md "vLLM" and
"Dense mistral3 towers".

Settings are environment variables read on your machine at `modal serve`/`modal deploy` time and baked into the
image's environment, so the container sees the same values:

    SCOUT_SERVE_MODEL        Hub id (cached on the Volume by upload.py prefetch) or a full checkpoint directory on the
                             Volume (/mnt/halo/checkpoints/<run>/checkpoint-N). Default
                             mistralai/Ministral-3-8B-Instruct-2512-BF16 (the main model; gpt-oss is optional).
    SCOUT_SERVE_FAMILY       gptoss | ministral3 | qwen3_5. Inferred from a Hub id; required for a Volume path.
    SCOUT_SERVE_NAME         Served model name of SCOUT_SERVE_MODEL, default "base" ("scout" for a checkpoint).
    SCOUT_SERVE_ADAPTER      Optional LoRA adapter directory on the Volume, served beside the base as "scout".
    SCOUT_SERVE_ADAPTERS     Optional, instead of the one above: several adapters as "name=dir,name=dir", each served
                             under its name beside the base (for comparing checkpoints from one server).
    SCOUT_SERVE_LORA_RANK    --max-lora-rank, default the largest lora_r of the adapters readable here, at least 32
                             (must be >= every adapter's lora_r and in vLLM's list; 64 for a combined stage-two adapter).
    SCOUT_SERVE_REVISION     Optional --revision for a Hub base (vLLM ignores the adapter's recorded revision).
    SCOUT_SERVE_GPU          Modal GPU, default "H200".
    SCOUT_SERVE_MAX_MODEL_LEN  Default per family: 16384 for Ministral 3 (exact on the hf route only below it),
                             21504 for gpt-oss (max_prompt_length 20480 + max_completion_length 1024), 32768 for
                             Qwen3.5 (its longest prompt seen is 29,858 tokens; max_prompt_length 30720 + 1024).
    SCOUT_SERVE_MAX_NUM_SEQS Default 32.
    SCOUT_SERVE_CONCURRENCY  Requests Modal routes to the one container at once, default 64.
    SCOUT_SERVE_SCALEDOWN    Seconds idle before the container stops, default 120.
    SCOUT_SERVE_MAX_HOURS    Hard lifetime of one container, default 4: the server kills itself after it.
    SCOUT_SERVE_APP          Modal app name, default "scout-vllm" (two servers at once need two names).
    SCOUT_SERVE_PROXY_AUTH   "1" adds Modal proxy auth (Modal-Key/Modal-Secret headers) on top of the API key.
    SCOUT_SERVE_EXTRA_ARGS   Further vllm serve flags, appended last.

The API key comes from the Modal Secret `scout-vllm-key` (key VLLM_API_KEY); it is never in this file or in a log.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import subprocess
import threading

import modal

HALO_VERSION = "1.3.0"
VLLM_IMAGE_TAG = f"public.ecr.aws/whitecircle/halo:vllm-0.32.0-{HALO_VERSION}"
VOLUME_NAME = "scout-halo"
MOUNT = "/mnt/halo"
PORT = 8000
SECRET_NAME = "scout-vllm-key"

MODEL = os.environ.get("SCOUT_SERVE_MODEL", "mistralai/Ministral-3-8B-Instruct-2512-BF16")
ADAPTER = os.environ.get("SCOUT_SERVE_ADAPTER", "")


def parse_adapters(single: str, several: str) -> dict[str, str]:
    """{served name: directory}. `single` is served as "scout"; `several` is "name=dir,name=dir"."""
    if single and several:
        raise ValueError("set SCOUT_SERVE_ADAPTER or SCOUT_SERVE_ADAPTERS, not both")
    adapters = {"scout": single} if single else {}
    for item in filter(None, (part.strip() for part in several.split(","))):
        name, sep, directory = item.partition("=")
        if not sep or not name or not directory:
            raise ValueError(f"SCOUT_SERVE_ADAPTERS item {item!r} is not name=dir")
        if name in adapters or name == "base":
            raise ValueError(f"SCOUT_SERVE_ADAPTERS repeats or reserves the name {name!r}")
        adapters[name] = directory
    return adapters


ADAPTERS = parse_adapters(ADAPTER, os.environ.get("SCOUT_SERVE_ADAPTERS", ""))
def adapter_rank(adapters: dict) -> int:
    """--max-lora-rank when SCOUT_SERVE_LORA_RANK is unset: the largest lora r among the adapters whose
    adapter_config.json is readable here (a combined stage-two adapter is rank 64), at least 32."""
    rank = 32
    for directory in adapters.values():
        try:
            rank = max(rank, int(json.loads((Path(directory) / "adapter_config.json").read_text())["r"]))
        except (OSError, ValueError, KeyError):
            continue
    return rank


LORA_RANK = int(os.environ.get("SCOUT_SERVE_LORA_RANK") or adapter_rank(ADAPTERS))
REVISION = os.environ.get("SCOUT_SERVE_REVISION", "")
GPU = os.environ.get("SCOUT_SERVE_GPU", "H200")
MAX_NUM_SEQS = int(os.environ.get("SCOUT_SERVE_MAX_NUM_SEQS", "32"))
CONCURRENCY = int(os.environ.get("SCOUT_SERVE_CONCURRENCY", "64"))
SCALEDOWN = int(os.environ.get("SCOUT_SERVE_SCALEDOWN", "120"))
MAX_HOURS = float(os.environ.get("SCOUT_SERVE_MAX_HOURS", "4"))
APP_NAME = os.environ.get("SCOUT_SERVE_APP", "scout-vllm")
PROXY_AUTH = os.environ.get("SCOUT_SERVE_PROXY_AUTH", "0") == "1"
EXTRA_ARGS = os.environ.get("SCOUT_SERVE_EXTRA_ARGS", "")

IS_VOLUME_PATH = MODEL.startswith(MOUNT + "/")
NAME = os.environ.get("SCOUT_SERVE_NAME", "scout" if IS_VOLUME_PATH else "base")


def infer_family(model: str) -> str:
    explicit = os.environ.get("SCOUT_SERVE_FAMILY", "")
    if explicit:
        return explicit
    if "gpt-oss" in model:
        return "gptoss"
    if "Ministral-3" in model:
        return "ministral3"
    if "Qwen3.5" in model:
        return "qwen3_5"
    raise ValueError(f"set SCOUT_SERVE_FAMILY (gptoss, ministral3 or qwen3_5) for {model!r}")


FAMILY = infer_family(MODEL)
if FAMILY not in {"gptoss", "ministral3", "qwen3_5"}:
    raise ValueError(f"SCOUT_SERVE_FAMILY={FAMILY!r}: use gptoss, ministral3 or qwen3_5")
# The training window (configs: max_prompt_length 20480 + max_completion_length 1024) for gpt-oss; Ministral 3 stays
# at 16384, below which the hf route is exact (its rows are all shorter: the longest final prompt seen is ~13,400).
DEFAULT_MAX_MODEL_LEN = {"gptoss": 21504, "ministral3": 16384, "qwen3_5": 32768}
MAX_MODEL_LEN = int(os.environ.get("SCOUT_SERVE_MAX_MODEL_LEN", str(DEFAULT_MAX_MODEL_LEN[FAMILY])))
if FAMILY == "ministral3" and MAX_MODEL_LEN > 16384:
    # On the config.json route vLLM applies no llama-4 query scale, so it is exact only below 16,384
    # (agent-docs/infrastructure/rollout-servers.md "Dense mistral3 towers").
    raise ValueError("Ministral 3 on the hf route must keep SCOUT_SERVE_MAX_MODEL_LEN <= 16384")
if ADAPTERS and LORA_RANK not in {1, 8, 16, 32, 64, 128, 256, 320, 512}:
    raise ValueError(f"SCOUT_SERVE_LORA_RANK={LORA_RANK} is not a vLLM --max-lora-rank value")


def vllm_command() -> list[str]:
    # No --api-key: vLLM 0.32.0 reads VLLM_API_KEY from the environment when the flag is absent
    # (vllm/entrypoints/serve/middleware/register.py), so the key stays out of argv and logs. The middleware guards
    # /v1, /v2, /inference and /cohere; /health, /tokenize and /metrics stay open (middleware/authenticate.py).
    cmd = [
        "vllm",
        "serve",
        MODEL,
        "--host",
        "0.0.0.0",
        "--port",
        str(PORT),
        "--served-model-name",
        NAME,
        "--max-model-len",
        str(MAX_MODEL_LEN),
        "--max-num-seqs",
        str(MAX_NUM_SEQS),
        "--gpu-memory-utilization",
        "0.90",
        # The loop's turns share long prefixes; the cache is what makes multi-turn cheap.
        "--enable-prefix-caching",
        # Raw completions only: no request may ask for logprobs (vLLM refuses logprobs above this cap).
        "--max-logprobs",
        "0",
        # No --weight-transfer-config, --return-tokens-as-token-ids or --logprobs-mode: those are the image's CMD
        # for RL weight sync, which this server does not do. No tool or reasoning parser: the loop parses itself.
    ]
    if REVISION:
        cmd += ["--revision", REVISION]
    if FAMILY == "ministral3":
        # config.json route: the class transformers trains (Mistral3ForConditionalGeneration), HF tokenizer, HF
        # shards. Needed for an HF-format Halo export and for an adapter whose keys use HF module names.
        cmd += ["--config-format", "hf", "--load-format", "hf", "--tokenizer-mode", "hf"]
        # Text only: no image budget for the Pixtral tower.
        cmd += ["--limit-mm-per-prompt", json.dumps({"image": 0})]
    if FAMILY == "qwen3_5":
        # Qwen3_5ForConditionalGeneration (the class Halo trains and saves; its hf_to_vllm_mapper reads the
        # model.language_model.* names a Halo LoRA uses). --language-model-only sets every modality's limit to 0
        # (vllm/config/multimodal.py), which skips building the vision tower (_mark_tower_model in
        # vllm/model_executor/models/interfaces.py). Prefix caching on this hybrid model caches the GatedDeltaNet
        # state at block boundaries (mamba_cache_mode "align", set by vllm/model_executor/models/config.py). The
        # default tokenizer mode is the HF tokenizer the loop renders with.
        cmd += ["--language-model-only"]
    if ADAPTERS:
        cmd += [
            "--enable-lora",
            # How many adapters one batch may mix. All of them, so requests for different checkpoints run together.
            "--max-loras",
            str(len(ADAPTERS)),
            "--max-lora-rank",
            str(LORA_RANK),
            "--lora-modules",
            *[f"{name}={directory}" for name, directory in ADAPTERS.items()],
        ]
    if EXTRA_ARGS:
        cmd += shlex.split(EXTRA_ARGS)
    return cmd


vllm_image = (
    modal.Image.from_registry(VLLM_IMAGE_TAG)
    .entrypoint([])
    # Without Modal's client inside the image, Modal's startup fails with "No module named 'grpclib'": the image's
    # PYTHONPATH puts Halo's sitecustomize first (human-docs/modal.md "Serving with vLLM"). Keep that PYTHONPATH.
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    # Modal reads the image's Python version through `python`; without one on PATH the deploy stops with "unable to
    # determine the version of Python installed in the Image" (seen 2026-12-07 with this image and Modal 1.7.0).
    .run_commands(
        'command -v python || ln -s "$(command -v python3)" /usr/local/bin/python',
        "python --version && python3 --version && command -v python python3",
    )
    .env(
        {
            # Off: the dev routes let any caller pause the engine or load weights (human-docs/modal.md).
            "VLLM_SERVER_DEV_MODE": "0",
            "HF_HOME": f"{MOUNT}/hf",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            # Same values inside the container as on the machine that deployed the app.
            **{key: value for key, value in os.environ.items() if key.startswith("SCOUT_SERVE_")},
        }
    )
)

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
app = modal.App(APP_NAME)


def _lifetime_guard(process: subprocess.Popen) -> None:
    """Stop the server after MAX_HOURS whatever the traffic, so a forgotten client cannot keep a GPU on."""
    print(f"[scout] lifetime limit reached ({MAX_HOURS} h); stopping vLLM", flush=True)
    process.terminate()
    try:
        process.wait(timeout=60)
    except subprocess.TimeoutExpired:
        process.kill()
    os._exit(0)


@app.function(
    image=vllm_image,
    gpu=GPU,
    volumes={MOUNT: volume},
    secrets=[modal.Secret.from_name(SECRET_NAME)],
    min_containers=0,
    max_containers=1,
    scaledown_window=SCALEDOWN,
    # Per-request limit for the web endpoint; the container's own lifetime is _lifetime_guard's.
    timeout=20 * 60,
    # Preemptible by default; nonpreemptible=True would cost 3x (Modal pricing page).
)
@modal.concurrent(max_inputs=CONCURRENCY)
@modal.web_server(port=PORT, startup_timeout=25 * 60, requires_proxy_auth=PROXY_AUTH)
def serve() -> None:
    api_key = os.environ.get("VLLM_API_KEY", "")
    if len(api_key) < 24:
        raise RuntimeError(f"Modal Secret {SECRET_NAME} must hold VLLM_API_KEY (24+ characters)")
    for directory in ADAPTERS.values():
        if not os.path.isfile(os.path.join(directory, "adapter_config.json")):
            raise FileNotFoundError(f"{directory} has no adapter_config.json on the Volume")
    if IS_VOLUME_PATH and not os.path.isfile(os.path.join(MODEL, "config.json")):
        raise FileNotFoundError(f"{MODEL} has no config.json on the Volume")
    cmd = vllm_command()
    print(f"[scout] {shlex.join(cmd)}", flush=True)
    process = subprocess.Popen(cmd)
    timer = threading.Timer(MAX_HOURS * 3600, _lifetime_guard, args=(process,))
    timer.daemon = True
    timer.start()
