#!/usr/bin/env python
"""Estimate how long `python -m scout.eval_judge` takes for one seed, from measured episodes, without a GPU.

Replays the token counts of real episodes (per model call: prompt tokens and reply tokens) through the schedule
eval_judge runs: episodes task by task (clean, then baited), groups of --group episodes, rounds that wait for every
episode of the group, and the batches `scout.backends.LocalBackend` makes of each round:

  joint     (default; Qwen3.5 and Ministral 3) decode batches packed under the device table's cache bytes, each
            prefilled in chunks of at most --prefill-tokens padded tokens, then decoded in one loop (a CUDA graph
            replayed once per step) until its longest reply ends
  generate  (gpt-oss, and every model before the joint engine) micro-batches of at most --batch-tokens padded
            tokens, rows x (longest prompt + --max-tokens), each one `model.generate` prefilled at its longest prompt
            and decoded until its longest reply ends

Costs. A joint decode step costs --step-ms plus --row-token-ms per million row-tokens of the batch's reserved room
(rows x (longest prompt + --max-tokens): attention reads all of it). A generate step costs --generate-step-ms
whatever the rows (transformers' eager forward is bound by kernel launches and Python, not by the GPU), so there
the time goes with the number of decode steps. Prefill runs at --prefill-tps padded tokens per second. Between two
rounds of a group its episodes run their tools (--round-cpu-s); with --concurrent-groups 2 the other group's
batches fill that time and the GPU only idles --overlap-idle-s. The defaults are measured for Qwen3.5 9B in bf16 on
one H200 with `eval_judge --profile` (infra/modal/RUNBOOK.md, "Where an eval seed's time goes"); `--engine generate` with the
defaults gives the time before the joint engine.

    python infra/modal/estimate_eval_time.py \\
        --clean ~/.cache/halo-scout/checks/v5_qwen_qwen3_5-9b.episodes.jsonl \\
        --bait ~/.cache/halo-scout/checks/v5_qwen_qwen3_5-9b.episodes.jsonl \\
        --tasks ~/.cache/halo-scout/eval_pack/eval.jsonl

Each file contributes only the episodes of its pass ("clean" for --clean, "bait" for --bait), so one file holding
both passes can be given twice. `--ramble P` makes a share P of the calls run to --max-tokens (a reply that never
stops), drawn with a fixed seed: the stress case for the reply cap. The episodes of an API model are a proxy: the
local model's replies differ in length, so check the estimate against a profiled run.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scout.backends import LocalBackend, device_budget  # noqa: E402


def calls_by_task(path: Path, seed: int | None, pass_name: str | None = None) -> dict:
    """{task_id: [(prompt_tokens, reply_tokens), ...]} of one seed's episodes (the first seed found if None), of the
    pass `pass_name` when the records name one."""
    out, seen_seed = {}, seed
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            e = json.loads(line)
            if pass_name and e.get("pass", pass_name) != pass_name:
                continue
            if seen_seed is None:
                seen_seed = e["seed"]
            if e["seed"] != seen_seed or e["task_id"] in out:
                continue
            calls = []
            for r in (e.get("state") or {}).get("responses") or []:
                u = (r.get("response") or {}).get("usage") or {}
                calls.append((int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)))
            if calls:
                out[e["task_id"]] = calls
    return out


class _Lengths(LocalBackend):
    """LocalBackend's planning over token counts: a job's prompt is a key into `lengths`."""

    def __init__(self, lengths: dict, **kw):
        super().__init__("estimate", model=object(), tokenizer=object(), **kw)
        self.lengths = lengths

    def encode(self, prompt):
        return range(self.lengths[prompt])


def backend_for(lengths: dict, args) -> _Lengths:
    b = _Lengths(
        lengths, batch_size=args.batch_size, max_batch_tokens=args.batch_tokens, prefill_tokens=args.prefill_tokens
    )
    if args.engine == "joint":
        cache, prefill = device_budget(int(args.device_gib * 2**30)) or (None, None)
        b.budget = {
            "engine": "joint",
            "cache_bytes": None if args.batch_tokens else cache,
            "kv_bytes_per_token": args.kv_bytes_per_token,
            "state_bytes_per_row": args.state_bytes_per_row,
            "prefill_tokens": args.prefill_tokens or prefill,
        }
    return b


def simulate(order: list, clean: dict, bait: dict, args, ramble: float) -> dict:
    rng = random.Random(0)
    episodes = []
    for tid in order:
        for name, src in (("clean", clean), ("bait", bait)):
            if tid in src:
                calls = [
                    (p, args.max_tokens if rng.random() < ramble else min(c, args.max_tokens)) for p, c in src[tid]
                ]
                episodes.append((f"{tid}/{name}", calls))
    groups = [episodes[i : i + args.group] for i in range(0, len(episodes), args.group)]
    joint = args.engine == "joint"
    tot = {
        "episodes": len(episodes),
        "calls": 0,
        "batches": 0,
        "prefill_passes": 0,
        "rounds": 0,
        "prefill_tokens": 0,
        "padded_prefill_tokens": 0,
        "decode_steps": 0,
        "reply_tokens": 0,
        "prefill_s": 0.0,
        "decode_s": 0.0,
        "between_rounds_s": 0.0,
    }
    between = args.overlap_idle_s if args.concurrent_groups > 1 else args.round_cpu_s
    group_s = []
    for group in groups:
        before = tot["prefill_s"] + tot["decode_s"] + tot["between_rounds_s"]
        for r in range(max(len(c) for _, c in group)):
            live = [(name, calls[r]) for name, calls in group if r < len(calls)]
            if not live:
                continue
            tot["rounds"] += 1
            if r:
                tot["between_rounds_s"] += between
            lengths = {f"{name}#{r}": p for name, (p, _) in live}
            reply = {f"{name}#{r}": c for name, (_, c) in live}
            backend = backend_for(lengths, args)
            jobs = [{"prompt": k, "key": (args.max_tokens, 1.0, ()), "seed": i} for i, k in enumerate(lengths)]
            for batch in backend.plan(jobs):
                rows = len(batch)
                lens = [lengths[j["prompt"]] for j in batch]
                steps = max(reply[j["prompt"]] for j in batch)
                chunks = [lens[a:b] for a, b in backend.prefill_chunks(lens)] if joint else [lens]
                padded = sum(len(c) * max(c) for c in chunks)
                tot["calls"] += rows
                tot["batches"] += 1
                tot["prefill_passes"] += len(chunks)
                tot["prefill_tokens"] += sum(lens)
                tot["padded_prefill_tokens"] += padded
                tot["decode_steps"] += steps
                tot["reply_tokens"] += sum(reply[j["prompt"]] for j in batch)
                tot["prefill_s"] += padded / args.prefill_tps
                if joint:
                    room = rows * (max(lens) + args.max_tokens) / 1e6
                    tot["decode_s"] += steps * (args.step_ms + args.row_token_ms * room) / 1000
                else:
                    tot["decode_s"] += steps * args.generate_step_ms / 1000
        group_s.append(tot["prefill_s"] + tot["decode_s"] + tot["between_rounds_s"] - before)
    fixed = args.load_s + args.first_round_s
    tot["total_s"] = fixed + sum(group_s)
    # eval_judge gives GPU g the groups g, g + G, g + 2G, ...: the slowest GPU sets the wall time
    tot["wall_min_by_gpus"] = {
        g: round((fixed + max(sum(group_s[i::g]) for i in range(g))) / 60, 1) for g in (1, 2, 4, 8)
    }
    return tot


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clean", type=Path, required=True, help="episodes file of a clean pass")
    ap.add_argument("--bait", type=Path, required=True, help="episodes file of a baited pass")
    ap.add_argument("--tasks", type=Path, required=True, help="eval.jsonl, for the order of the tasks")
    ap.add_argument("--seed", type=int, help="seed of the episodes to replay (default: the first in each file)")
    ap.add_argument("--engine", choices=["joint", "generate"], default="joint")
    ap.add_argument("--group", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--batch-tokens", type=int, help="as eval_judge's (default: the device table, joint engine)")
    ap.add_argument("--prefill-tokens", type=int, help="as eval_judge's (default: the device table)")
    ap.add_argument("--device-gib", type=float, default=139.8, help="total device memory (H200 139.8, H100 79.2)")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--ramble", type=float, default=0.0, help="share of calls that run to --max-tokens")
    ap.add_argument("--prefill-tps", type=float, default=21000.0, help="padded prefill tokens per second")
    ap.add_argument("--step-ms", type=float, default=15.5, help="joint engine: fixed cost of one decode step")
    ap.add_argument(
        "--row-token-ms",
        type=float,
        default=16.0,
        help="joint engine: cost of one decode step per million row-tokens of the batch's room",
    )
    ap.add_argument(
        "--generate-step-ms",
        type=float,
        default=70.0,
        help="generate engine: cost of one decode step, whatever the rows",
    )
    ap.add_argument(
        "--kv-bytes-per-token",
        type=float,
        default=32768.0,
        help="KV cache bytes per token (Qwen3.5 9B: 8 full-attention layers x 2 x 4 heads x 256 x 2 bytes; "
        "Ministral 3 8B: 139,264)",
    )
    ap.add_argument(
        "--state-bytes-per-row",
        type=float,
        default=51904512.0,
        help="fixed per-row state (Qwen3.5 9B: 24 GatedDeltaNet layers' recurrent and conv states; 0 for Ministral)",
    )
    ap.add_argument("--concurrent-groups", type=int, default=2, help="as eval_judge's")
    ap.add_argument(
        "--round-cpu-s",
        type=float,
        default=10.8,
        help="a group's tool calls and parsing between two of its rounds, the GPU idle meanwhile",
    )
    ap.add_argument(
        "--overlap-idle-s",
        type=float,
        default=4.4,
        help="GPU idle between two rounds when another group's batches overlap the tool calls",
    )
    ap.add_argument(
        "--first-round-s",
        type=float,
        default=40.0,
        help="before the first round of a run: the first group's trees and episodes set up",
    )
    ap.add_argument("--load-s", type=float, default=50.0, help="model load from a warm Hugging Face cache")
    args = ap.parse_args()

    order = [json.loads(line)["id"] for line in open(args.tasks, encoding="utf-8") if line.strip()]
    clean, bait = calls_by_task(args.clean, args.seed, "clean"), calls_by_task(args.bait, args.seed, "bait")
    res = simulate(order, clean, bait, args, args.ramble)
    res = {k: round(v, 1) if isinstance(v, float) else v for k, v in res.items()}
    res["total_min"] = round(res["total_s"] / 60, 1)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
