#!/usr/bin/env python
"""Render offline GRPO rows the way scripts/training/grpo/offline.py does and measure them in tokens, on CPU.

Uses Halo's own pieces (chat_template_kwargs, render_prompt_completions, render_chat_template) with the config's
tokenizer and chat template, so a template error (a tool-call id Mistral refuses, a tool without a description) or a
prompt longer than max_prompt_length (Halo LEFT-truncates it silently) shows up here, not on a GPU. It also sums the
tokens one epoch forwards, which with the smoke run's seconds per step gives the cost of the real run.

It does not reproduce the tokenizer setup of load_model_and_tokenizer (pad/bos/eos overrides, added tokens): the
configs set none of those.

Usage:
    PYTHONPATH=$HALO_SRC .venv/bin/python infra/modal/check_rows.py rows.jsonl \
        --config infra/modal/configs/gptoss-20b-lora.yaml --halo-src $HALO_SRC [--limit 200]
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from functools import partial
from pathlib import Path

# $HALO_SRC, else this repository when it is a Halo checkout (the fork the project is staged into).
_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HALO_SRC = os.environ.get("HALO_SRC") or (str(_ROOT) if (_ROOT / "halo").is_dir() else None)


def percentile(values: list[int], q: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * (len(ordered) - 1)))]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("rows", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--halo-src", default=DEFAULT_HALO_SRC, required=DEFAULT_HALO_SRC is None)
    parser.add_argument("--limit", type=int, default=0, help="check only the first N rows (0 = all)")
    args = parser.parse_args()

    sys.path.insert(0, args.halo_src)
    from transformers import AutoTokenizer

    from halo.configs.parser import _load_yaml
    from halo.data.chat_render import render_chat_template
    from halo.data.conversation import chat_template_kwargs
    from halo.data.pipeline.prompt_completion import render_prompt_completions

    config = dict(_load_yaml(str(args.config.resolve())))
    max_prompt = config.get("max_prompt_length", 512)
    max_completion = config.get("max_completion_length")
    tokenizer = AutoTokenizer.from_pretrained(config["model_name_or_path"], token=False)
    template = config.get("chat_template")
    if template:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from validate_configs import template_file  # the mounted repo's paths map to this checkout

        template_path = template_file(template, Path(args.halo_src))
        tokenizer.chat_template = template_path.read_text() if template_path.is_file() else template

    prompt_lens: list[int] = []
    completion_lens: list[int] = []
    epoch_tokens = 0
    over_prompt = over_completion = failed = rows = 0
    with args.rows.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            if args.limit and rows >= args.limit:
                break
            rows += 1
            row = json.loads(line)
            try:
                kwargs = chat_template_kwargs(
                    row,
                    interleaved_thinking=False,
                    tools_field=config.get("tools_field"),
                    reasoning_effort_field=config.get("reasoning_effort_field"),
                )
                prompt_text, completion_texts = render_prompt_completions(
                    partial(render_chat_template, tokenizer, **kwargs),
                    row["prompt"],
                    [("completions", completion) for completion in row["completions"]],
                )
            except Exception as exc:
                failed += 1
                print(f"line {line_no}: render failed: {type(exc).__name__}: {exc}")
                continue
            prompt_len = len(tokenizer(prompt_text, add_special_tokens=False)["input_ids"])
            prompt_lens.append(prompt_len)
            over_prompt += max_prompt is not None and prompt_len > max_prompt
            kept_prompt = min(prompt_len, max_prompt) if max_prompt else prompt_len
            for text in completion_texts:
                completion_len = len(tokenizer(text, add_special_tokens=False)["input_ids"])
                completion_lens.append(completion_len)
                over_completion += max_completion is not None and completion_len > max_completion
                kept_completion = min(completion_len, max_completion) if max_completion else completion_len
                # Offline GRPO forwards prompt + completion once per completion row (no prefix sharing).
                epoch_tokens += kept_prompt + kept_completion

    report = {
        "rows": rows,
        "render_failures": failed,
        "completions": len(completion_lens),
        "prompt_tokens": {
            "max": max(prompt_lens, default=0),
            "p50": percentile(prompt_lens, 0.5),
            "p95": percentile(prompt_lens, 0.95),
            "mean": round(statistics.fmean(prompt_lens), 1) if prompt_lens else 0,
        },
        "completion_tokens": {
            "max": max(completion_lens, default=0),
            "p50": percentile(completion_lens, 0.5),
            "p95": percentile(completion_lens, 0.95),
        },
        "rows_over_max_prompt_length": over_prompt,
        "completions_over_max_completion_length": over_completion,
        "max_prompt_length": max_prompt,
        "max_completion_length": max_completion,
        "tokens_forwarded_per_epoch": epoch_tokens,
    }
    print(json.dumps(report, indent=2))
    problems = failed + over_prompt + over_completion
    if problems:
        print("FAIL: fix the rows (or the lengths) before training; truncated rows train on a different prompt")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
