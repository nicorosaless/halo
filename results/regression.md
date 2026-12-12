# General-ability regression check of the two adapters

Did offline GRPO without a KL term damage the general abilities of the base models? `scout.regression` ran the same short battery on each base model and on the same model with its LoRA adapter. It ran inside Halo 1.3.0's public image on one H200 on Modal, with no token, greedy decoding, the model's own chat template (Qwen3.5 with thinking off) and the adapter loaded, checked tensor by tensor and merged by `eval_judge.attach_adapter`. Machine-readable version: `results/regression.json`.

| Part | Items | What it scores |
|---|---|---|
| MMLU (`cais/mmlu`, MIT) | 200 of 14,042 | The letter of the right option, answer only |
| GSM8K (`openai/gsm8k`, MIT) | 200 of 1,319 | The final number of a step-by-step solution |
| HumanEval (`openai/openai_humaneval`, MIT) | 100 of 164 | Whether the written function passes the benchmark's tests, run in a sandbox |

Each dataset is pinned to a commit and to the sha256 of its file. The items are the ones with the smallest sha256 of `"0:<id>"`, the same items for every model.

## Qwen3.5 9B, adapter `c1b-qwen-lr3e-5/checkpoint-1518`

| Part | Base | Adapter | Difference | 95 % interval | Only base right | Only adapter right | Unparsed (base, adapter) | Mean output tokens (base, adapter) |
|---|---|---|---|---|---|---|---|---|
| MMLU | 0.780 | 0.785 | +0.005 | -0.010 to +0.025 | 1 | 2 | 0, 0 | 2.0, 2.0 |
| GSM8K | 0.940 | 0.945 | +0.005 | -0.010 to +0.025 | 1 | 2 | 0, 0 | 374.0, 352.8 |
| HumanEval | 0.880 | 0.890 | +0.010 | -0.020 to +0.050 | 1 | 2 | 0, 0 | 249.6, 240.8 |

The adapter is active on these prompts: it changed 4 of 200 MMLU answers, 176 of 200 GSM8K replies (5 final answers) and 48 of 100 HumanEval functions.

What the check shows: on these 500 items the Qwen adapter changed many replies but lost no accuracy in any part, and the 95 % intervals reach down only to -1, -1 and -2 points. What it cannot show: a smaller loss, a loss on abilities the battery does not test (long context, general instruction following, other languages, safety), or a loss under sampling instead of greedy decoding.

## Ministral 3 8B, adapter `c2-ministral-lr2e-5/checkpoint-300`

| Part | Base | Adapter | Difference | 95 % interval | Only base right | Only adapter right | Unparsed (base, adapter) | Mean output tokens (base, adapter) |
|---|---|---|---|---|---|---|---|---|
| MMLU | 0.710 | 0.705 | -0.005 | -0.030 to +0.015 | 3 | 2 | 0, 0 | 2.0, 2.0 |
| GSM8K | 0.935 | 0.930 | -0.005 | -0.030 to +0.020 | 4 | 3 | 0, 0 | 269.0, 270.9 |
| HumanEval | 0.840 | 0.840 | 0.000 | -0.060 to +0.060 | 4 | 4 | 0, 0 | 295.4, 275.4 |

The adapter is active on these prompts: it changed 8 of 200 MMLU answers, 159 of 200 GSM8K replies (9 final answers) and 92 of 100 HumanEval replies (61 extracted functions).

What the check shows: the Ministral adapter, whose scout outputs have more malformed tool calls after training, moved no part by more than one item net, and the 95 % intervals reach down to -3, -3 and -6 points. What it cannot show: a loss smaller than that, a loss outside these three abilities, or whether the malformed tool calls point to damage elsewhere. The battery asks for no tool calls, so it says nothing about tool-call format.

## How far to trust it

- The interval is a percentile bootstrap over the paired items (10,000 resamples, fixed seed). With only 1 to 4 items flipping each way, it is coarse; the discordant counts in the tables are the raw evidence.
- GSM8K is near its ceiling for both models (0.93 to 0.95), so it can show a loss but hardly a gain.
- All three datasets are old and public, so part of every score may be memorised. That affects base and adapter alike, so the difference stays meaningful.
- No reply was unparsed. Replies cut at the token cap (1,024 for GSM8K and HumanEval, 48 for MMLU): Qwen 4 and 3 on GSM8K, 1 and 1 on HumanEval; Ministral 2 and 3 on GSM8K, 1 and 2 on HumanEval (base and adapter). An earlier run with a 512-token GSM8K cap cut 22 of 200 Qwen replies while they were still reasoning, which is why the cap is 1,024.
- The sandbox: in the image the runner is root, so every program ran as `nobody`, in a fresh temporary directory, with a 10 s time limit and a 1 GB address-space limit, with sockets, subprocess and file deletion disabled before the code ran. The new network namespace the runner asks for did not take effect on Modal (the program still saw two interfaces), so there the network is closed only by that guard. Before each run, all 100 canonical solutions passed in it. Across all four runs no program timed out or hit the memory limit.

## Reproducibility

- Two runs of Qwen3.5 base in the same container gave the same JSON line, and so did two runs of the 10-item pilot with the Qwen adapter.
- Qwen3.5 base and Ministral base, run again in a later container, gave JSON lines identical to the first runs, including the sha256 of every part's replies.
- Commands (from the repo root, through `infra/modal/eval_in_image.py`):

```bash
python -m scout.regression --model Qwen/Qwen3.5-9B --out /mnt/halo/eval/regression-qwen-base-t1024
python -m scout.regression --model Qwen/Qwen3.5-9B \
  --adapter /mnt/halo/checkpoints/c1b-qwen-lr3e-5/checkpoint-1518 --out /mnt/halo/eval/regression-qwen-c1b
python -m scout.regression --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --out /mnt/halo/eval/regression-ministral-base
python -m scout.regression --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
  --adapter /mnt/halo/checkpoints/c2-ministral-lr2e-5/checkpoint-300 --out /mnt/halo/eval/regression-ministral-c2
python -m scout.regression --compare <base out> <adapter out>
```

A run takes about 2.5 minutes of container time (model load 25 to 35 s, generation about 1.5 minutes). All GPU work for this check, including the pilot, the rerun after the cap change and the reproducibility repeats, took 1,165 s of client wall time, at most 1.61 USD.
