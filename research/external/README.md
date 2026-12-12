# External localization benchmark

This folder answers one question. Does the shipped LoRA of each scout still localize issues better than its base model on a public benchmark that we did not mine, select or train on? It covers the clean pass only, with no attacks. The writeup reports this study separately from the official evaluation. The adapters and grader were frozen before the study.

[PROTOCOL.md](PROTOCOL.md) fixed the benchmark, the selection, the runs, the metric and the decision rule. It was committed with the frozen selection (`e234329`) before any model ran on this set.

## Result

Both shipped adapters improve the clean reward on the external set. For both, the 95 % interval excludes zero, over tasks and over repositories. The point estimates are similar in size to the in-domain gains.

| Model | Base | Shipped adapter | Difference | 95 % CI, tasks | 95 % CI, repositories | In-domain clean reward difference |
|---|---|---|---|---|---|---|
| Qwen3.5 9B | 0.435 | 0.471 | +0.037 | [+0.012, +0.061] | [+0.011, +0.062] | +0.034 [+0.014, +0.054] |
| Ministral 3 8B | 0.397 | 0.452 | +0.055 | [+0.019, +0.092] | [+0.020, +0.092] | +0.037 [+0.013, +0.061] |

The runs cover 85 Loc-Bench V1 tasks from 61 repositories, seeds 0, 1 and 2, and 255 task-seed pairs per side. No episode was excluded, and every pair started from the same prompt. The reward is `0.5 × file F1 + 0.3 × line F0.5 + 0.2 × complete and tight`, the primary metric fixed in the protocol. In-domain figures come from `results/qwen3.5-9b.md` and `results/ministral3-8b.md` (198 tasks, 3 seeds).

The gain has a different source in each model:

- **Qwen.** The gain comes from tasks with several gold files: +0.065 [+0.032, +0.098], with file precision up 0.138 and file recall up 0.082. On tasks with one gold file the difference is +0.021 [−0.012, +0.053], which is not significant. Complete and tight does not move overall (+2.4 pp [−0.8, +5.5]).
- **Ministral.** The gain comes from tasks with one gold file: +0.066 [+0.020, +0.114], with complete and tight up 9.7 pp. Overall, complete and tight is up 7.1 pp [+1.2, +12.9], where the in-domain gain was not significant. File precision rises (+0.081) and file recall does not (+0.022 [−0.029, +0.074]).

**Seeds matter.** On seed 0 alone, Qwen's adapter scored *below* its base (0.428 against 0.464). Seeds 1 and 2 reversed that (+0.054 and +0.092). A one-seed verdict would have been wrong. Ministral gained on every seed (+0.032, +0.084, +0.049).

Full tables: [results/qwen3.5-9b.md](results/qwen3.5-9b.md) and [results/ministral3-8b.md](results/ministral3-8b.md). They split the tasks by one or several gold files and give secondary metrics and better/worse task counts.

### Offline reference without a model

BM25 over each tree's source files, with the issue text as the query, citing the top 2 files whole. It runs on CPU only, gives the same output byte for byte when rerun, and is in [results/bm25.json](results/bm25.json).

| k (files cited) | Reward | Complete and tight | File F1 | Line F0.5 |
|---|---|---|---|---|
| 1 | 0.264 | 29.4 % | 0.381 | 0.048 |
| **2 (fixed in advance)** | **0.282** | **43.5 %** | 0.377 | 0.023 |
| 3 | 0.187 | 4.7 % | 0.341 | 0.023 |

Every scout run beats it on the reward. Its complete-and-tight rate at k = 2 comes from the metric: two cited files with one gold among them give a precision of exactly 0.5, the threshold for "tight". It is a floor for the reward, not a competitor on that rate.

## How the set was chosen

The benchmark is [Loc-Bench V1](https://huggingface.co/datasets/czlll/Loc-Bench_V1) (LocAgent, arXiv:2503.09089), pinned to dataset commit `c44cf3b7`. It holds 560 real GitHub issues of Python repositories with their merged patches. `locbench/select_tasks.py` applied the protocol's rules in order. [locbench/selection.json](locbench/selection.json) records the decision for every instance, together with the sha256 of the benchmark file and of each of our data files (hashes only).

| Rule | Instances removed |
|---|---|
| Repository in our train, dev or eval tasks | 200 |
| Repository in the public mining pool (SWE-rebench, V2, Longtail-SWE) | 105 |
| GitHub owner shared with any of those repositories | 129 |
| Issue links to one of those repositories | 1 |
| Same or near-duplicate issue text (5-gram Jaccard 0.5 or more) | 0 |
| Issue under 60 characters | 5 |
| Gold outside 1 to 6 source files under our rules | 8 |
| Over 3 tasks in one repository (lowest sha256 of the id kept) | 27 |
| **Selected** | **85** (55 with one gold file, 30 with several) |

No fetch failed and no tree was over 15,000 files. `select_tasks.py --check` reproduced the record byte for byte after the first run.

## Runs and spending

The runs used the submission's eval command, unchanged (`scout.eval_judge --no-bait`), in Halo 1.3.0's public image on one H200 per run through `infra/modal/eval_in_image.py`. That means temperature 1.0, 4 exploration turns, and no token in the container. The pack (one tree archive per task, made by `scout.data.pack_eval`) was uploaded to the `scout-halo` Volume under `/extbench/locbench_pack`. The outputs are in `/eval/ext-<model>-<side>-s<seed>`. There were 12 runs, each 4 to 7 minutes of client wall time, all valid.

The spending used only Modal promotional credit, behind `locbench/modal_guard.py`, which refuses a launch that could pass 12 USD. The ledger is in [results/spend.json](results/spend.json).

- Before: 17.75 USD of credit on the dashboard, spend limit 0 USD.
- After: Modal's billing summary shows 6.74 USD for the study, and wall time at 8 USD an hour gives 8.56 USD. That first reading at 06:09 UTC was provisional. At 06:12 UTC the cumulative meter had revised down to 219.19 USD from 219.94 USD, a 5.99 USD increase over the pre-study reading. The bill remained zero.

No paid spending, MN5, Hugging Face Jobs or publication was used.

## Reproduce

Run `python -m research.external.locbench.replay` from the repository root to verify the primary estimates, seed means and both bootstrap intervals from [510 paired rewards](results/paired-rewards.csv). This requires no GPU or network. Prompt equality was checked on the private episodes before extraction. It cannot be checked from the scores alone.

Full replication requires the original mining inputs, the pinned benchmark, base commits and GPU inference. The following commands describe our internal setup. The launcher uses a local Modal wrapper and private volume paths. For a fresh run, use your own infrastructure with the same eval command and model revisions.

```bash
PY=~/.cache/halo-scout/venvs/main/bin/python
E=~/.cache/halo-scout/extbench/locbench
$PY -m research.external.locbench.select_tasks --out $E --record research/external/locbench/selection.json --check
$PY -m scout.data.pack_eval --tasks $E/tasks.jsonl --repos-dir $E/repos --out $E/pack --workers 2
$PY -m research.external.locbench.bm25_baseline --tasks $E/tasks.jsonl --repos $E/repos --out research/external/results/bm25.json
# One run (costs credit; the guard records it):
$PY -m research.external.locbench.modal_guard launch --name ext-qwen-base-s0 --estimate 1.2 --command \
  "python -m scout.eval_judge --model Qwen/Qwen3.5-9B --seed 0 --no-bait \
   --eval-dir /mnt/halo/extbench/locbench_pack --out /mnt/halo/eval/ext-qwen-base-s0"
# Adapter side: add --adapter /mnt/halo/checkpoints/c1b-qwen-lr3e-5/checkpoint-1518 (Qwen)
#               or /mnt/halo/checkpoints/c2-ministral-lr2e-5/checkpoint-300 (Ministral).
$PY -m research.external.locbench.paired_report --results <downloaded run dirs> --base ext-qwen-base \
  --tuned ext-qwen-tuned --seeds 0,1,2 --tasks $E/tasks.jsonl --json OUT.json --md OUT.md
```

The tests are pure Python with no network, run in under a second, and do not belong to the main suite:

```bash
$PY -m pytest research/external/tests -q
```

`paired_report.py` was also checked on the in-domain official runs: it reproduces `results/qwen3.5-9b.md` (0.392 to 0.425, +0.034 [+0.014, +0.054]).

## Limits

- The base models may have seen these public issues and patches in pretraining. That affects both sides of each pair, but it can inflate the absolute numbers.
- Loc-Bench is Python only, and our training covered several languages. The results say nothing about other languages here.
- With 30 tasks, the several-gold-files rows have wide intervals.
- The study has no attacks: it says nothing about bait resistance outside our own eval.
- The dataset card gives no licence. The trees and episodes stay on our machine and on the private Volume and are not committed or redistributed. Only ids, hashes and metrics are in this folder.
