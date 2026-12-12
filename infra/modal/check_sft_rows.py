#!/usr/bin/env python
"""Check SFT rows the way scripts/training/sft.py trains them, on CPU: which tokens train, and how long rows are.

For every row it renders the conversation with Halo's own SFT path (tokenize_training_row with the config's
conversation_field and tools_field), masks it with the collator's completion-span code
(mask_batch_to_completion_spans with the config's assistant_message_template and train_on_last_assistant_only), and
checks that the trained tokens are exactly the last assistant message: the text the chat template adds for that
message (render of the whole conversation minus the render of the conversation before it) with the template's
turn terminator, preceded by the marker when the template writes the marker as part of the message before (Ministral's
[/INST] and [/TOOL_RESULTS]); Halo's spans include the marker (resolve_completion_spans, include_marker). Qwen3.5's
marker is part of the assistant message's own text. It reports rows whose trained text differs, rows where the
marker is not found, and rows over max_length (Halo drops them).

Usage:
    PYTHONPATH=$HALO_SRC .venv/bin/python infra/modal/check_sft_rows.py rows.jsonl \
        --config infra/modal/configs/v7-qwen3.5-9b-sft.yaml --halo-src $HALO_SRC [--limit 200]
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HALO_SRC = os.environ.get("HALO_SRC") or (str(_ROOT) if (_ROOT / "halo").is_dir() else None)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("rows", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--halo-src", default=DEFAULT_HALO_SRC, required=DEFAULT_HALO_SRC is None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--show", type=int, default=2, help="print this many mismatching rows")
    args = parser.parse_args()
    sys.path.insert(0, args.halo_src)
    import torch
    from transformers import AutoTokenizer

    from halo.configs.parser import _load_yaml
    from halo.data.chat_render import render_chat_template
    from halo.data.completion_spans import mask_batch_to_completion_spans, resolve_span_bounds
    from halo.data.conversation import chat_template_kwargs
    from halo.data.pipeline.text_rows import tokenize_training_row
    from halo.data.turn_markers import resolve_eos_token_ids, tokenize_response_template

    config = dict(_load_yaml(str(args.config.resolve())))
    tokenizer = AutoTokenizer.from_pretrained(config["model_name_or_path"], token=False)
    field = config.get("conversation_field", "prompt")
    tools_field = config.get("tools_field")
    marker = config["assistant_message_template"]
    last_only = bool(config.get("train_on_last_assistant_only"))
    max_length = config.get("max_length")
    eos = resolve_eos_token_ids(tokenizer)
    marker_ids = tokenize_response_template(marker, tokenizer)
    bounds = resolve_span_bounds(tokenizer, marker_ids, eos)

    rows = same = differ = missing = over = 0
    lengths, trained = [], []
    with args.rows.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            if args.limit and rows >= args.limit:
                break
            rows += 1
            row = json.loads(line)
            tok = tokenize_training_row(row, tokenizer, eos, conversation_field=field, tools_field=tools_field)
            ids = list(tok["input_ids"])
            lengths.append(len(ids))
            over += max_length is not None and len(ids) > max_length
            batch = {"input_ids": torch.tensor([ids]), "labels": torch.tensor([ids])}
            batch = mask_batch_to_completion_spans(
                batch, marker_ids, eos, last_only, marker, tokenizer=tokenizer, span_bounds=bounds
            )
            mask = batch["labels"][0] != -100
            got = tokenizer.decode([i for i, m in zip(ids, mask.tolist(), strict=True) if m])
            conv = row[field]
            kwargs = chat_template_kwargs(row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=None)
            full = render_chat_template(tokenizer, conv, add_generation_prompt=False, **kwargs)
            head = render_chat_template(tokenizer, conv[:-1], add_generation_prompt=False, **kwargs)
            want = full[len(head) :] if full.startswith(head) else None
            trained.append(int(mask.sum()))
            if not mask.any():
                missing += 1
                ok = False
            else:
                g, w = got.strip("\n"), (want or "").strip("\n")
                ok = want is not None and (g == w or (not w.startswith(marker) and g == marker + w))
            if ok:
                same += 1
            else:
                differ += 1
                if differ <= args.show:
                    print(f"line {line_no} ({row.get('extra_kind')}, turn {row.get('turn')}): trained {got[:300]!r}\n   expected {str(want)[:300]!r}")
    report = {
        "rows": rows,
        "trained_text_is_the_last_assistant_message": same,
        "trained_text_differs": differ,
        "marker_not_found": missing,
        "rows_over_max_length": over,
        "max_length": max_length,
        "row_tokens": {"max": max(lengths, default=0), "p50": int(statistics.median(lengths)) if lengths else 0},
        "trained_tokens": {"max": max(trained, default=0), "p50": int(statistics.median(trained)) if trained else 0, "total": sum(trained)},
    }
    print(json.dumps(report, indent=2))
    return 1 if (differ or over) else 0


if __name__ == "__main__":
    sys.exit(main())
