"""Run a rows file through the steps Halo's offline GRPO runs before the first forward, on CPU.

check_rows.py renders each row on its own. Two failures of 2026-12-07 only showed inside Halo's own pipeline:
the `datasets` JSON loader types every column from the first block of the file (a file that starts with rows whose
`tools` is null cannot take a string later), and a rendered prompt over a `List(Json)` column was stored as its
characters by the released 1.3.0 code. This script does what scripts/training/grpo/offline.py does, with Halo's
functions: load the file with `datasets`, apply the chat template through `coordinated_map`, tokenize and expand
with `tokenize_offline_grpo_rows`. It needs a Halo checkout on PYTHONPATH and no GPU.

  PYTHONPATH=<halo checkout> python infra/modal/check_halo_pipeline.py rows.jsonl \\
      --tokenizer Qwen/Qwen3.5-9B --max-prompt-length 30720 --max-completion-length 1024 --limit 200

The whole file is loaded (that is where a cast error shows); `--limit` bounds the rows that are rendered and
tokenized, taken from the start of the file, and 0 means all.
"""

from __future__ import annotations

import argparse
import collections
import json
from functools import partial


def render_row(row, tokenizer, tools_field):
    # The body of render_offline_grpo_row in scripts/training/grpo/offline.py (that module imports wandb and a
    # trainer, which a CPU check does not need).
    from halo.data.chat_render import render_chat_template
    from halo.data.conversation import chat_template_kwargs
    from halo.data.pipeline.prompt_completion import render_prompt_completions

    template_kwargs = chat_template_kwargs(
        row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=None
    )
    row["prompt"], row["completions"] = render_prompt_completions(
        partial(render_chat_template, tokenizer, **template_kwargs),
        row["prompt"],
        [("completions", completion) for completion in row["completions"]],
    )
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("rows")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--tools-field", default="tools")
    parser.add_argument("--max-prompt-length", type=int, default=30720)
    parser.add_argument("--max-completion-length", type=int, default=1024)
    parser.add_argument("--advantage-method", default="quantile_norm")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--num-proc", type=int, default=2)
    args = parser.parse_args()

    import datasets
    from transformers import AutoTokenizer

    from halo.data.pipeline.coordinated_map import coordinated_map
    from halo.trainers.grpo.offline.group_rows import tokenize_offline_grpo_rows

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    dataset = datasets.load_dataset("json", data_files=args.rows)["train"]
    report = {
        "rows_loaded": len(dataset),
        "features": {name: str(feature) for name, feature in dataset.features.items()},
    }
    if "turn" in dataset.column_names:
        turns = collections.Counter(dataset["turn"])
        report["rows_by_turn"] = {"final" if turn is None else str(turn): count for turn, count in turns.items()}
    sample = dataset if not args.limit else dataset.select(range(min(args.limit, len(dataset))))
    rendered = coordinated_map(
        sample,
        partial(render_row, tokenizer=tokenizer, tools_field=args.tools_field),
        desc="Applying chat templates",
        num_proc=args.num_proc,
    )
    first = rendered[0]
    if not isinstance(first["prompt"], str) or not all(isinstance(c, str) for c in first["completions"]):
        raise SystemExit(
            f"FAIL: rendered prompt is {type(first['prompt']).__name__}, not text "
            "(a List(Json) column stored as characters: is the Halo code the competition branch?)"
        )
    tokenized = coordinated_map(
        rendered,
        tokenize_offline_grpo_rows,
        num_proc=args.num_proc,
        remove_columns=rendered.column_names,
        desc="Tokenizing and expanding",
        batched=True,
        batch_size=32,
        with_indices=True,
        fn_kwargs=dict(
            processing_class=tokenizer,
            max_prompt_length=args.max_prompt_length,
            max_completion_length=args.max_completion_length,
            advantage_method=args.advantage_method,
            best_completion_emphasis=0.0,
            eos_token_ids=frozenset({tokenizer.eos_token_id}),
            drop_degenerate_groups=True,
        ),
    )
    prompt_lengths = [len(ids) for ids in tokenized["prompt_input_ids"]]
    completion_lengths = [len(ids) for ids in tokenized["completion_input_ids"]]
    report.update(
        rows_rendered=len(rendered),
        training_rows=len(tokenized),
        groups=len(set(tokenized["group_id"])),
        prompt_tokens_max=max(prompt_lengths),
        completion_tokens_max=max(completion_lengths),
        prompts_at_the_cap=sum(length >= args.max_prompt_length for length in prompt_lengths),
    )
    print(json.dumps(report, indent=1))
    if report["prompts_at_the_cap"]:
        raise SystemExit("FAIL: a prompt reaches max_prompt_length and would be cut from the left")
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
