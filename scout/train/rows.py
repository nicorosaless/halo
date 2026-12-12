"""Offline GRPO rows for Halo from scout episode states.

Halo's offline GRPO (scripts/training/grpo/offline.py, agent-docs/training-methods/
grpo/offline.md) reads one row per group:

  prompt            the shared conversation, as the chat template reads it
  completions       one message list per completion (here: one assistant message)
  rewards           one float per completion
  tools             the tool declarations as JSON text; the recipe sets
                    `tools_field: tools` and Halo passes them as `tools=`
  reasoning_effort  only when the adapter pins a level (`reasoning_effort_field`)

Halo renders `prompt` and `prompt + completion` with the same apply_chat_template
call the adapter makes and trains on the completion text, so the messages are
written in the template's shape (`adapter.template_messages`), with tool-call
arguments as JSON text: the text the model wrote for gpt-oss and Ministral (their
templates write it as is, and Halo leaves it alone), the parsed arguments for Qwen3.5
(its template writes one block per argument, so Halo parses the text into a mapping
first, as the adapter does). The JSON loader keeps every message's own keys:
messages with different keys load as `Json` values, not structs padded with nulls.

A final-answer row declares the tools the final-phase prompt declared
(`adapter.final_tools`: none for Ministral and Qwen3.5, so `tools` is null and Halo
passes no tools), and a forced final header (gpt-oss) is part of the completion text:
the template writes a last answer without reasoning as that header, the answer and
<|return|>, so `prompt + completion` rendered by Halo is the very text of the rollout.

A completion the length limit cut (finish_reason "length", or no end of turn) never
enters a row: Halo would close it with an EOS where the text went on, which teaches
a stop (halo/data/pipeline/prompt_completion.py _close_completions).

Halo drops columns it does not know at tokenization, so rows also carry
`task_id`, `n_distinct_rewards` (a group whose rewards are all equal trains
nothing) and `canonical` (per completion: whether the row's text is the very text
the model sampled, so the update is on the tokens it generated).

  python -m scout.train.rows groups.jsonl --out rows.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import sys

from scout.tools import TOOL_SPECS

TOOLS_FIELD = "tools"
REASONING_EFFORT_FIELD = "reasoning_effort"


def distinct_rewards(rewards) -> int:
    return len({round(float(r), 6) for r in rewards})


def is_cut(raw) -> bool:
    """Whether a raw generation ({"finish_reason", "truncated"}) was cut by the length limit."""
    return isinstance(raw, dict) and (raw.get("finish_reason") == "length" or bool(raw.get("truncated")))


def make_row(
    adapter,
    prompt: list,
    completions: list,
    rewards: list,
    raws: list | None = None,
    tools=TOOL_SPECS,
    check: bool = True,
    meta: dict | None = None,
) -> tuple:
    """(row or None, report). `prompt` and `completions` are neutral messages
    (scout.chat.base); `raws` optionally gives each completion's raw generation as
    {"text", "finish_reason", "prefix" (optional)}, to say which completions are
    canonical. `tools` are the declarations the rollout prompt had (None for none).

    A completion is dropped (report["dropped"]: [(index, reason)]) when its raw
    generation was cut by the length limit ("truncated"), when it is not assistant
    messages only, when the template writes nothing for it (Ministral refuses an
    empty turn), when the template raises, or when the render of prompt + completion
    does not start with the render of the prompt (Halo raises on that). With `check` False nothing is rendered (no tokenizer needed) and
    `canonical` is left out. The row is None when no completion is left.
    """
    if len(completions) != len(rewards):
        raise ValueError(f"{len(completions)} completions but {len(rewards)} rewards")
    if raws is not None and len(raws) != len(completions):
        raise ValueError(f"{len(completions)} completions but {len(raws)} raw generations")
    report = {"dropped": [], "canonical": []}
    prompt_text = gen_prompt = None
    if check:
        prompt_text = adapter.render(prompt, tools, add_generation_prompt=False)
        gen_prompt = adapter.render(prompt, tools, add_generation_prompt=True)
    keep = []
    for i, (comp, r) in enumerate(zip(completions, rewards, strict=False)):
        if not isinstance(r, (int, float)) or isinstance(r, bool) or not math.isfinite(r):
            raise ValueError(f"completion {i}: reward {r!r} is not a finite number")
        if raws is not None and is_cut(raws[i]):
            report["dropped"].append((i, "truncated"))
            continue
        if not comp or any(m.get("role") != "assistant" for m in comp):
            report["dropped"].append((i, "not_assistant"))
            continue
        shaped = adapter.template_messages(comp)
        if not shaped:
            report["dropped"].append((i, "empty"))
            continue
        canonical = None
        if check:
            try:
                full = adapter.render(prompt + comp, tools, add_generation_prompt=False)
            except Exception as e:  # the template refuses the message
                report["dropped"].append((i, f"render_failed: {type(e).__name__}"))
                continue
            if not full.startswith(prompt_text):
                report["dropped"].append((i, "prefix_broken"))
                continue
            if raws is not None and raws[i] is not None:
                fin = raws[i].get("finish_reason") == "stop"
                sampled = (raws[i].get("prefix") or "") + (raws[i].get("text") or "")
                canonical = full == gen_prompt + adapter.closed_text(sampled, fin)
        keep.append((shaped, float(r), canonical))
    if not keep:
        return None, report
    row = {
        "prompt": adapter.template_messages(prompt),
        "completions": [k[0] for k in keep],
        "rewards": [k[1] for k in keep],
        TOOLS_FIELD: None if tools is None else json.dumps(tools, ensure_ascii=False),
    }
    effort = adapter.template_kwargs().get("reasoning_effort")
    if effort:
        row[REASONING_EFFORT_FIELD] = effort
    row["n_distinct_rewards"] = distinct_rewards(row["rewards"])
    if check and raws is not None:
        row["canonical"] = [k[2] for k in keep]
        report["canonical"] = row["canonical"]
    row.update(meta or {})
    return row, report


def row_from_group(adapter, group: dict, check: bool = True, tools=TOOL_SPECS) -> tuple:
    """Row of a group written by scout.train.sample_finals: its prompt and its finals,
    with the tools of the final-phase prompt (`tools`: the episode's declarations)."""
    finals = group["finals"]
    return make_row(
        adapter,
        group["prompt"],
        [[f["message"]] for f in finals],
        [f["reward"] for f in finals],
        raws=[f.get("raw") for f in finals],
        tools=adapter.final_tools(tools),
        check=check,
        meta={"task_id": group.get("task_id")},
    )


def row_from_turn_group(adapter, group: dict, check: bool = True, tools=TOOL_SPECS) -> tuple:
    """Row of an exploration group written by scout.train.sample_explore: its prompt (the
    conversation before the turn) and each branch's sampled turn (one assistant message,
    with its tool calls) with the branch's reward. The tools stay declared (`tools`: the
    episode's declarations), as they were when the turn was sampled. The row carries the
    turn in a `turn` column, which Halo drops like `task_id`."""
    branches = group["branches"]
    return make_row(
        adapter,
        group["prompt"],
        [[b["message"]] for b in branches],
        [b["reward"] for b in branches],
        raws=[b.get("raw") for b in branches],
        tools=tools,
        check=check,
        meta={"task_id": group.get("task_id"), "turn": group.get("turn")},
    )


def row_from_episode(adapter, state: dict, reward: float, check: bool = True) -> tuple:
    """A one-completion row of an episode state: the conversation sent in the last model
    call, and the assistant message that call produced. A group of one trains nothing;
    this is for checking rows against real rollouts."""
    last = state["responses"][-1]
    n = last["n_sent"]
    raw = last["response"].get("raw")
    tools = adapter.final_tools(TOOL_SPECS) if last.get("tool_choice") == "none" else TOOL_SPECS
    return make_row(
        adapter,
        state["messages"][:n],
        [state["messages"][n : n + 1]],
        [reward],
        raws=[raw] if raw else None,
        tools=tools,
        check=check,
        meta={"task_id": state.get("task_id")},
    )


def main(argv=None):
    from scout.chat import ADAPTERS, family_of, get_adapter

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("groups", help="groups file written by scout.train.sample_finals")
    ap.add_argument("--out", required=True)
    ap.add_argument("--adapter", choices=sorted(ADAPTERS))
    ap.add_argument("--tokenizer", help="tokenizer the adapter renders with (default: the family's model)")
    ap.add_argument("--min-group", type=int, default=2, help="drop rows with fewer completions")
    args = ap.parse_args(argv)
    groups = [json.loads(line) for line in open(args.groups, encoding="utf-8") if line.strip()]
    family = args.adapter or (family_of(args.tokenizer) if args.tokenizer else groups[0].get("adapter"))
    adapter = get_adapter(family, model_id=args.tokenizer)
    n_rows = n_dropped = n_small = n_cut = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for g in groups:
            row, rep = row_from_group(adapter, g)
            n_dropped += len(rep["dropped"])
            n_cut += sum(reason == "truncated" for _, reason in rep["dropped"])
            if row is None or len(row["rewards"]) < args.min_group:
                n_small += 1
                continue
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n_rows += 1
    print(
        f"{n_rows} rows, {n_small} groups too small, {n_dropped} completions dropped ({n_cut} cut by the length "
        f"limit)",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
