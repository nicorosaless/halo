"""Put scout data, Halo configs and model weights on the `scout-halo` Modal Volume.

Layout on the Volume (mounted at /mnt/halo by every scout Modal app):

    /data/<name>.jsonl         offline GRPO rows (the configs read /mnt/halo/data/scout-train.jsonl)
    /configs/<name>.yaml       infra/modal/configs/*.yaml
    /hf/hub/...                Hugging Face cache (HF_HOME=/mnt/halo/hf), filled by `prefetch`
    /checkpoints/<run>/        training output (train_offline_grpo.py)
    /eval/                     eval outputs (eval_in_image.py)

Local commands (no GPU, no container; they only talk to Modal's Volume API):

    python infra/modal/upload.py check-data rows.jsonl              # shape check only, uploads nothing
    python infra/modal/upload.py data rows.jsonl --name scout-train.jsonl
    python infra/modal/upload.py configs
    python infra/modal/upload.py dir ~/.cache/halo-scout/eval_pack /eval_pack

Model weights, downloaded by a CPU-only Modal container (cheap) instead of on a GPU at startup:

    modal run infra/modal/upload.py::prefetch --model unsloth/gpt-oss-20b-BF16
    modal run infra/modal/upload.py::prefetch --model mistralai/Ministral-3-8B-Instruct-2512-BF16
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import modal

VOLUME_NAME = "scout-halo"
MOUNT = "/mnt/halo"
CONFIG_DIR = Path(__file__).resolve().parent / "configs"
DEFAULT_TOOLS_FIELD = "tools"

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
app = modal.App("scout-upload")

prefetch_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub[hf_xet]==1.33.0")
    .env({"HF_HOME": f"{MOUNT}/hf", "HF_HUB_DISABLE_TELEMETRY": "1", "HF_XET_HIGH_PERFORMANCE": "1"})
)


@app.function(image=prefetch_image, volumes={MOUNT: volume}, cpu=4, memory=8192, timeout=2 * 3600)
def prefetch_model(model: str, revision: str | None = None) -> str:
    """Download a public Hub repo into the Volume's HF cache. No token: both scout base models are public."""
    from huggingface_hub import snapshot_download

    path = snapshot_download(
        model,
        revision=revision,
        token=False,
        # Ministral ships both HF shards and consolidated.safetensors; keep both so no loader downloads on a GPU.
        ignore_patterns=["README.md", ".gitattributes"],
        max_workers=16,
    )
    volume.commit()
    return path


@app.local_entrypoint()
def prefetch(model: str, revision: str = "") -> None:
    print(prefetch_model.remote(model, revision or None))


# ---------------------------------------------------------------------------------------------------------------
# Local CLI
# ---------------------------------------------------------------------------------------------------------------


def _is_message_list(value) -> bool:
    return isinstance(value, list) and all(isinstance(m, dict) and "role" in m for m in value)


def check_rows(path: Path, tools_field: str = DEFAULT_TOOLS_FIELD) -> dict:
    """Offline GRPO shape (agent-docs/training-methods/grpo/offline.md "Dataset") plus the scout's own needs.
    Token lengths need the tokenizer: infra/modal/check_rows.py measures them with Halo's renderer."""
    errors: list[str] = []
    group_sizes: Counter = Counter()
    tied = rows = with_system = 0
    max_prompt_chars = max_completion_chars = 0
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            rows += 1
            where = f"line {line_no}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"{where}: not JSON ({exc})")
                continue
            prompt, completions, rewards = row.get("prompt"), row.get("completions"), row.get("rewards")
            if not _is_message_list(prompt) or not prompt:
                errors.append(f"{where}: prompt must be a non-empty list of messages")
                continue
            if not isinstance(completions, list) or not all(_is_message_list(c) and c for c in completions):
                errors.append(f"{where}: completions must be a list of non-empty message lists")
                continue
            if not isinstance(rewards, list) or len(rewards) != len(completions):
                errors.append(f"{where}: rewards must have one float per completion")
                continue
            if not all(isinstance(r, (int, float)) and not isinstance(r, bool) and math.isfinite(r) for r in rewards):
                errors.append(f"{where}: every reward must be a finite number")
                continue
            # null is a final-answer row of Ministral or Qwen3.5, whose final-phase prompt declares no tools
            if tools_field not in row or row[tools_field] in ("", []):
                errors.append(f"{where}: no {tools_field!r} column (tools_field in the configs)")
            elif isinstance(row[tools_field], str):
                try:
                    json.loads(row[tools_field])
                except json.JSONDecodeError:
                    errors.append(f"{where}: {tools_field!r} is a string but not JSON")
            for message in prompt + [m for c in completions for m in c]:
                content = message.get("content")
                if isinstance(content, list) and any(part.get("type") == "image" for part in content):
                    errors.append(f"{where}: image content (offline GRPO is text-only)")
                    break
            if any(m.get("role") != "assistant" for c in completions for m in c):
                errors.append(f"{where}: completions may hold assistant messages only")
            if prompt[0].get("role") == "system":
                with_system += 1
            group_sizes[len(completions)] += 1
            tied += len(set(rewards)) <= 1
            max_prompt_chars = max(max_prompt_chars, len(json.dumps(prompt, ensure_ascii=False)))
            max_completion_chars = max(
                max_completion_chars, max(len(json.dumps(c, ensure_ascii=False)) for c in completions)
            )
            if len(errors) >= 50:
                errors.append("... stopping after 50 errors")
                break
    if rows and with_system < rows:
        errors.append(
            f"{rows - with_system} row(s) have no leading system message: Ministral 3's hub template then inserts a "
            f"dated default system prompt (agent-docs/models/ministral3.md)"
        )
    return {
        "rows": rows,
        "group_sizes": dict(sorted(group_sizes.items())),
        "tied_groups": tied,
        "tied_share": round(tied / rows, 3) if rows else None,
        "max_prompt_json_chars": max_prompt_chars,
        "max_completion_json_chars": max_completion_chars,
        "errors": errors,
    }


def _print_report(report: dict) -> bool:
    for key, value in report.items():
        if key != "errors":
            print(f"{key}: {value}")
    for error in report["errors"]:
        print(f"ERROR {error}")
    return not report["errors"]


def cmd_check_data(args) -> int:
    return 0 if _print_report(check_rows(args.path, args.tools_field)) else 1


def cmd_data(args) -> int:
    if not args.skip_check and not _print_report(check_rows(args.path, args.tools_field)):
        print("not uploading: fix the rows or pass --skip-check")
        return 1
    remote = f"/data/{args.name or args.path.name}"
    with volume.batch_upload(force=args.force) as batch:
        batch.put_file(args.path, remote)
    print(f"uploaded {args.path} -> {VOLUME_NAME}:{remote} ({MOUNT}{remote} in the containers)")
    return 0


def cmd_configs(args) -> int:
    paths = sorted(CONFIG_DIR.glob("*.yaml"))
    with volume.batch_upload(force=True) as batch:
        for path in paths:
            batch.put_file(path, f"/configs/{path.name}")
    print(f"uploaded {len(paths)} configs -> {VOLUME_NAME}:/configs/")
    return 0


def cmd_dir(args) -> int:
    with volume.batch_upload(force=args.force) as batch:
        batch.put_directory(args.local, args.remote)
    print(f"uploaded {args.local} -> {VOLUME_NAME}:{args.remote}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check-data", help="check offline GRPO rows locally; uploads nothing")
    check.add_argument("path", type=Path)
    check.add_argument("--tools-field", default=DEFAULT_TOOLS_FIELD)
    check.set_defaults(func=cmd_check_data)

    data = sub.add_parser("data", help="check and upload a JSONL to /data/")
    data.add_argument("path", type=Path)
    data.add_argument("--name", help="remote file name, default the local one (configs read scout-train.jsonl)")
    data.add_argument("--tools-field", default=DEFAULT_TOOLS_FIELD)
    data.add_argument("--skip-check", action="store_true")
    data.add_argument("--force", action="store_true", help="overwrite an existing remote file")
    data.set_defaults(func=cmd_data)

    configs = sub.add_parser("configs", help="upload infra/modal/configs/*.yaml to /configs/ (overwrites)")
    configs.set_defaults(func=cmd_configs)

    directory = sub.add_parser("dir", help="upload a local directory")
    directory.add_argument("local", type=Path)
    directory.add_argument("remote")
    directory.add_argument("--force", action="store_true")
    directory.set_defaults(func=cmd_dir)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
