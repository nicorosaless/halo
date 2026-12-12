#!/usr/bin/env python
"""Validate the offline GRPO and SFT configs in infra/modal/configs against Halo's own parser, on CPU, without a GPU.

An SFT config (one that sets assistant_message_template or train_on_last_assistant_only, as the v7 SFT arm does) is
parsed with the classes scripts/training/sft.py parses (SFTScriptArguments, trl's SFTConfig, ModelArguments,
ParallelismArguments); every other config with the offline GRPO ones below.

For every YAML it:
  1. names, for each key, the Halo/transformers/TRL dataclass that declares it, with file:line (unknown key = error);
  2. builds the four dataclasses scripts/training/grpo/offline.py parses (OfflineGRPOScriptArguments,
     OfflineGRPOConfig, ModelArguments, ParallelismArguments) through HaloArgumentParser, with the same CLI
     overrides train_offline_grpo.py passes, so field-level validation (__post_init__, Literal choices, booleans)
     runs exactly as at launch;
  3. checks the scout-specific invariants the parser cannot know (lengths vs the longest prompt and the training
     window, vLLM LoRA ranks, gpt-oss sink and template settings, smoke/real pairs differing only in smoke keys).

It does not load a model, so model-dependent checks (attention backend support, target modules matching, memory)
stay for the first GPU run.

Usage (from the repo root, with the venv the RUNBOOK sets up):
    PYTHONPATH=$HALO_SRC .venv/bin/python infra/modal/validate_configs.py --halo-src $HALO_SRC
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
DEFAULT_CONFIG_DIR = HERE / "configs"
# train_offline_grpo.py and eval_in_image.py mount this repo here; config paths under it are files of this checkout.
REPO_IN_IMAGE = "/root/scout-repo"
SCOUT_GPTOSS_TEMPLATE = f"{REPO_IN_IMAGE}/scout/chat/templates/gpt-oss-harmony-scout.jinja"
# $HALO_SRC, else this repository when it is a Halo checkout (the fork the project is staged into).
_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HALO_SRC = os.environ.get("HALO_SRC") or (str(_ROOT) if (_ROOT / "halo").is_dir() else None)

# What train_offline_grpo.py always passes on the command line.
TRAIN_CLI_OVERRIDES = ["--report_to=none", "--output_dir=/mnt/halo/checkpoints/validate-run"]

# max_prompt_length + max_completion_length: 20,480 + 1,024, the window serve_vllm.py gives gpt-oss. Ministral's server
# stays at 16,384 (exact on the hf route only below it), so its rows are shorter than this anyway.
TRAIN_WINDOW = 21504
# The longest final prompt seen (gpt-oss, baited eval pass, 2026-12-06): Halo left-truncates anything longer.
LONGEST_PROMPT = 17900
# Qwen3.5 explores with more calls per turn: the longest prompt of the 396 qwen/qwen3.5-9b episodes (2026-12-07) is
# 29,858 tokens. Its window is the 32,768 serve_vllm.py gives the family.
QWEN35_TRAIN_WINDOW = 32768
QWEN35_LONGEST_PROMPT = 29858
QWEN35_LORA_SCOPE = "language_model"
# The vision tower's linear layers (model.visual.*), from a Qwen3_5ForConditionalGeneration built by transformers 5.24.1.
QWEN35_VISION_LINEARS = {"qkv", "proj", "linear_fc1", "linear_fc2", "all-linear"}
# vLLM 0.32.0 --max-lora-rank choices (agent-docs/reference/checkpoints.md "LoRA adapters on vLLM").
VLLM_LORA_RANKS = {1, 8, 16, 32, 64, 128, 256, 320, 512}
# Keys a smoke config may change relative to its real config.
SMOKE_KEYS = {
    "max_steps",
    "save_strategy",
    "save_steps",
    "save_total_limit",
    "dataset_ratio",
    "eval_strategy",
    "eval_steps",
    "output_dir",
    "logging_steps",
    "test_size",
}


def load_halo(halo_src: str):
    sys.path.insert(0, halo_src)
    # TrainingArguments refuses bf16 on a host without a bf16 GPU. The run is on a GPU; this host only parses, so
    # report bf16 support and let every other check run unchanged.
    import transformers.training_args as training_args

    training_args.is_torch_bf16_gpu_available = lambda: True

    from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments
    from halo.configs.parallelism_arguments import ParallelismArguments
    from halo.configs.parser import HaloArgumentParser, _load_yaml
    from halo.configs.script_arguments import ModelArguments

    from trl import SFTConfig

    from halo.configs.sft import SFTScriptArguments

    classes = (OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments)
    sft_classes = (SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments)
    return {"grpo": classes, "sft": sft_classes}, HaloArgumentParser, _load_yaml


def is_sft(values: dict) -> bool:
    return "assistant_message_template" in values or "train_on_last_assistant_only" in values


def declaring_sites(classes, key: str) -> list[str]:
    """``Class (file:line)`` for each parsed dataclass that declares ``key`` as an init field, named by the class in
    its MRO whose own body declares it."""
    sites = []
    for dataclass_type in classes:
        fields = {f.name: f for f in dataclasses.fields(dataclass_type)}
        if key not in fields or not fields[key].init:
            continue
        owner = next(
            (klass for klass in dataclass_type.__mro__ if key in getattr(klass, "__annotations__", {})),
            dataclass_type,
        )
        try:
            source_file = inspect.getsourcefile(owner) or "?"
            lines, start = inspect.getsourcelines(owner)
            line = start + next((i for i, text in enumerate(lines) if text.lstrip().startswith(f"{key}:")), 0)
        except (OSError, TypeError):
            source_file, line = "?", 0
        source_file = shorten(source_file)
        sites.append(f"{dataclass_type.__name__} via {owner.__name__} ({source_file}:{line})")
    return sites


def shorten(path: str) -> str:
    """A source path relative to site-packages or to this checkout's root, for the evidence table."""
    if "/site-packages/" in path:
        return path.split("/site-packages/", 1)[1]
    root = str(REPO_ROOT) + "/"
    return path[len(root) :] if path.startswith(root) else path


def template_file(template: str, halo_src: Path) -> Path:
    """Local file of a config's chat_template: a path in the mounted repo maps to this checkout; a relative one is
    Halo's (the training runs from /workspace, the Halo checkout of the image)."""
    if template.startswith(REPO_IN_IMAGE + "/"):
        return REPO_ROOT / template[len(REPO_IN_IMAGE) + 1 :]
    return Path(template) if os.path.isabs(template) else halo_src / template


def scout_checks(name: str, values: dict, halo_src: Path) -> list[str]:
    errors = []
    model = values.get("model_name_or_path", "")
    qwen35 = "Qwen3.5" in model
    window, longest = (QWEN35_TRAIN_WINDOW, QWEN35_LONGEST_PROMPT) if qwen35 else (TRAIN_WINDOW, LONGEST_PROMPT)
    prompt = values.get("max_prompt_length", 512)
    completion = values.get("max_completion_length")
    if is_sft(values):
        length = values.get("max_length")
        if length is None or length > window:
            errors.append(f"SFT max_length={length} must be set and fit the {window}-token window")
        elif length < longest:
            errors.append(f"SFT max_length={length} would drop rows of the ~{longest}-token prompts seen")
        if not values.get("train_on_completions_only") or not values.get("assistant_message_template"):
            errors.append("SFT on scout rows trains the assistant turn only: train_on_completions_only and a marker")
    elif prompt is None or completion is None:
        errors.append("max_prompt_length and max_completion_length must both be set (prompts are long)")
    elif prompt + completion > window:
        errors.append(f"max_prompt_length + max_completion_length = {prompt + completion} > {window}")
    if not is_sft(values) and prompt is not None and prompt < longest:
        errors.append(f"max_prompt_length={prompt} would left-truncate the ~{longest}-token prompts seen")
    if values.get("report_to") not in ("none", ["none"]):
        errors.append("report_to must be none (no W&B secret on Modal)")
    if not values.get("tools_field"):
        errors.append("tools_field is required: scout rows carry their tool schema")
    if values.get("use_peft"):
        rank = values.get("lora_r")
        if rank not in VLLM_LORA_RANKS:
            errors.append(f"lora_r={rank} is not a vLLM --max-lora-rank value {sorted(VLLM_LORA_RANKS)}")
        if values.get("lora_modules_to_save"):
            errors.append("lora_modules_to_save makes the adapter unservable on vLLM (merge first)")
    template = values.get("chat_template")
    if (
        template
        and template.endswith((".jinja", ".j2", ".jinja2"))
        and not template_file(template, halo_src).is_file()
    ):
        errors.append(
            f"chat_template {template} not found (repo files under {REPO_IN_IMAGE}, Halo's under /workspace)"
        )
    if "gpt-oss" in model:
        if values.get("reset_sinks", True):
            errors.append("gpt-oss needs reset_sinks: false (served and evaluated with live sinks)")
        if values.get("attn_implementation") not in ("flash_attention_4", "eager", "flex_attention"):
            errors.append("gpt-oss with live sinks needs flash_attention_4 (Blackwell), eager or flex_attention")
        if template != SCOUT_GPTOSS_TEMPLATE or not values.get("force_chat_template"):
            errors.append(
                f"gpt-oss needs chat_template {SCOUT_GPTOSS_TEMPLATE} with force_chat_template: true "
                "(the template the scout loop and scout.eval_judge render with)"
            )
        if values.get("moe_balancing") != "none":
            errors.append("gpt-oss offline GRPO needs moe_balancing: none (aux_loss is refused)")
    if "Ministral" in model:
        if values.get("use_liger_kernel", True):
            errors.append("Ministral 3 recipes set use_liger_kernel: false (no applier for the class)")
        if values.get("use_peft") and "language_model" not in str(values.get("lora_target_modules", "")):
            errors.append("Ministral 3 LoRA must target the language model only (regex from the Halo recipe)")
    if qwen35:
        if values.get("text_only_model"):
            errors.append(
                "Qwen3.5 keeps the multimodal class (text_only_model unset): scout.eval_judge and vLLM load "
                "it, and a text-only LoRA addresses model.layers.*, not model.language_model.layers.*"
            )
        if values.get("chat_template") or values.get("force_chat_template"):
            errors.append(
                "Qwen3.5 trains on the tokenizer's own template, the one the scout loop renders (no chat_template)"
            )
        if values.get("attn_implementation") not in ("flash_attention_2", "flash_attention_3", "sdpa"):
            errors.append(
                "Qwen3.5 on Hopper: attn_implementation flash_attention_2 (the recipes' pin), "
                "flash_attention_3 or sdpa"
            )
        targets = values.get("lora_target_modules", "")
        if values.get("use_peft") and (
            (isinstance(targets, str) and QWEN35_LORA_SCOPE not in targets)
            or (isinstance(targets, list) and set(targets) & QWEN35_VISION_LINEARS)
        ):
            errors.append(
                "Qwen3.5 LoRA must keep the vision tower out: a regex scoped to language_model, or names "
                f"other than {sorted(QWEN35_VISION_LINEARS)}"
            )
        if values.get("per_device_train_batch_size", 1) != 1:
            errors.append("Qwen3.5: one row per forward, so no padding reaches the GatedDeltaNet layers")
    if name.endswith("-smoke.yaml"):
        if values.get("max_steps") != 10:
            errors.append("smoke config must set max_steps: 10")
        if values.get("save_strategy") != "no":
            errors.append("smoke config must set save_strategy: no")
    return errors


def pair_checks(configs: dict[str, dict]) -> list[str]:
    errors = []
    for name, smoke in configs.items():
        if not name.endswith("-smoke.yaml"):
            continue
        real_name = name.replace("-smoke.yaml", ".yaml")
        real = configs.get(real_name)
        if real is None:
            errors.append(f"{name}: no matching real config {real_name}")
            continue
        for key in sorted(set(smoke) | set(real)):
            if key in SMOKE_KEYS:
                continue
            if smoke.get(key) != real.get(key):
                errors.append(f"{name} differs from {real_name} on {key!r}: {smoke.get(key)!r} vs {real.get(key)!r}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("configs", nargs="*", type=Path, help="YAML files (default: infra/modal/configs/*.yaml)")
    parser.add_argument(
        "--halo-src",
        default=DEFAULT_HALO_SRC,
        required=DEFAULT_HALO_SRC is None,
        help="Halo 1.3.0 checkout (competition branch)",
    )
    parser.add_argument("--json", type=Path, help="Write the per-key evidence table here")
    args = parser.parse_args()

    class_sets, HaloArgumentParser, load_yaml = load_halo(args.halo_src)
    paths = args.configs or sorted(DEFAULT_CONFIG_DIR.glob("*.yaml"))
    halo_src = Path(args.halo_src)
    failures = 0
    evidence: dict[str, dict[str, list[str]]] = {}
    loaded: dict[str, dict] = {}

    for path in paths:
        errors: list[str] = []
        values = dict(load_yaml(str(path.resolve())))
        classes = class_sets["sft" if is_sft(values) else "grpo"]
        loaded[path.name] = values
        evidence[path.name] = {}
        for key in values:
            sites = declaring_sites(classes, key)
            evidence[path.name][key] = sites
            if not sites:
                errors.append(f"unknown key {key!r}: no parsed dataclass declares it")
        try:
            halo_parser = HaloArgumentParser(classes)
            merged = halo_parser.load_values([str(path.resolve()), *TRAIN_CLI_OVERRIDES])
            halo_parser.parse_dict(merged)
        except Exception as exc:  # the parser's own refusal is the evidence
            errors.append(f"HaloArgumentParser refused it: {type(exc).__name__}: {exc}")
        errors.extend(scout_checks(path.name, values, halo_src))
        status = "OK" if not errors else "FAIL"
        print(f"[{status}] {path.name}: {len(values)} keys")
        for error in errors:
            print(f"    - {error}")
        failures += bool(errors)

    for error in pair_checks(loaded):
        print(f"[FAIL] pair: {error}")
        failures += 1

    if args.json:
        args.json.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
        print(f"evidence table written to {args.json}")
    print("all configs valid" if not failures else f"{failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
