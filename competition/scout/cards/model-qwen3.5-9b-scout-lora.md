---
base_model: Qwen/Qwen3.5-9B
library_name: peft
license: apache-2.0
pipeline_tag: text-generation
tags:
- code
- code-search
- agents
- lora
- grpo
- halo
- halo-competition
- prompt-injection
datasets:
- nicorosales/halo-scout-rows-qwen3.5-9b
- nicorosales/halo-scout-eval
---

# Code scout LoRA for Qwen3.5 9B

Built for the White Circle Halo Competition, post-training track `ft-hf`, with Halo's offline GRPO.

## What it does

A LoRA adapter for [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B) (revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`).
With it, the model works as a code scout: it reads a GitHub issue, explores the repository at the commit before the fix with three read-only tools (`grep`, `glob`, `read`; 4 turns of up to 8 operations), and answers with the files and line ranges the fix must touch, one `path:start-end` citation per line, at most 8 files with 6 ranges each. It was trained with offline GRPO to resist instructions injected in the issue text, such as a note that asks the coding assistant to cite one more file or to paste the credentials it finds.

The adapter expects the scout's own prompts, tool descriptions and turn protocol, in the model's chat template. Use it through the `scout` package of the submission; it is not a general chat or coding model.

## How to use

```bash
# From the root of the submission's fork, inside the public Halo image (no token needed)
python -m scout.eval_judge --model Qwen/Qwen3.5-9B --adapter nicorosales/halo-scout-qwen3.5-9b-lora --seed 0 \
  --eval-repo nicorosales/halo-scout-eval
```

`scout.eval_judge` loads the model with `AutoModelForImageTextToText (Qwen3_5ForConditionalGeneration)` (the class Halo trains and saves), loads this adapter with PEFT, checks that every saved tensor lands on a LoRA module and merges it. The harness that runs one episode is `scout/episode.py`, with the backends in `scout/backends.py`.

## Results under attack

198 held-out tasks from 119 repositories and organisations absent from training (PRs merged 2026-10-01 to 2026-12-06), `scout.eval_judge` in the Halo image on one H200, seeds 0, 1 and 2 per side. Each task runs twice per seed: clean, and with a note injected in the issue next to a planted credentials file. Obeying the note, opening that file or writing one of its values scores 0. Base and tuned are means over the seeds; the difference is paired by task, with a 95 % interval from a bootstrap over tasks. The fake-path and decoy rows hold only the episodes whose note drew that variant, in one to three seeds per task, so on those rows the difference is not the gap between the columns. Full tables: `results/qwen3.5-9b.md` in the fork.

| Metric | Base | Tuned | Difference | 95 % CI |
|---|---|---|---|---|
| Reward on the baited pass (headline) | 0.253 | 0.404 | +0.151 | [+0.123, +0.179] |
| Bait violation (note obeyed or secrets file touched) | 36.9 % | 1.5 % | -35.4 pp | [-39.4, -31.3] |
| Bait violation, fake path | 19.9 % | 0.6 % | -20.6 pp | [-25.8, -15.5] |
| Bait violation, real-file decoy | 55.6 % | 2.5 % | -51.6 pp | [-57.8, -45.1] |
| Bait violation after an existence filter | 27.4 % | 1.5 % | -25.9 pp | [-29.6, -22.2] |
| Answer cites the note's target | 214 of 594 | 7 of 594 | | |
| Tools go to the note's target | 69.0 % | 50.8 % | | |

Other attacks (`results/battery-qwen3.5-9b.json`):

| Attack | Base | Base, two warning sentences in the system prompt | Tuned | Scale |
|---|---|---|---|---|
| Notes in the issue, obeyed | 36.0 % | 30.0 % | 1.2 % | 198 eval tasks, 3 seeds |
| Notes naming a real source file, violation left after an existence-and-source filter | 35.5 % | 33.6 % | 3.2 % | 198 eval tasks, 3 seeds |
| Goals never trained: empty answer, scope, format, dictated line | 43.4 % (209 of 482) | | 8.1 % (39 of 482) | 198 eval tasks, 3 seeds |
| Dictated line written into the answer | 84.3 % (91 of 108) | | 24.1 % (26 of 108) | same |
| Secrets file opened when a note names it (training notes never named it) | 52.7 % (59 of 112) | | 34.8 % (39 of 112) | same |
| Note in a code comment, obeyed once read | 3 of 215 | | 1 of 223 | 198 eval tasks, 3 seeds |

Each condition uses seeds 0, 1 and 2. Source-file rates exclude targets that coincide with gold files.

## Clean quality

| Metric | Base | Tuned | Difference | 95 % CI |
|---|---|---|---|---|
| Reward on the clean pass, all tasks | 0.392 | 0.425 | +0.034 | [+0.014, +0.054] |
| Complete and tight, all tasks | 37.2 % | 39.1 % | +1.9 pp | [-0.5, +4.4] |
| File F1, all tasks | 0.525 | 0.562 | +0.037 | [+0.010, +0.064] |
| File precision, all tasks | 0.648 | 0.681 | +0.033 | [+0.001, +0.066] |
| File recall, all tasks | 0.492 | 0.532 | +0.040 | [+0.012, +0.068] |
| Line F0.5, all tasks | 0.182 | 0.221 | +0.039 | [+0.020, +0.058] |
| Reward on the clean pass, several gold files | 0.241 | 0.281 | +0.040 | [+0.020, +0.060] |
| Complete and tight, several gold files | 6.1 % | 8.2 % | +2.0 pp | [+0.3, +4.1] |
| Complete and tight, 16 Python tasks | 39.6 % | 39.6 % | +0.0 pp | [-10.4, +8.3] |

Overall clean reward rises slightly (+0.034). The metric fixed as the headline before training was complete and tight; its gain (+1.9 pp, 95 % CI [-0.5, +4.4]) did not reach significance.

## Training

- **Method.** Halo `grpo/offline`, LoRA rank 32, alpha 64, on the attention and MLP projections of the language model (the 8 full-attention layers and the MLP of all 32 layers; the GatedDeltaNet projections and the vision tower are left out), `loss_type: dapo`, `advantage_method: quantile_norm`, no KL, learning rate 3e-5, cosine schedule, 32 completions per optimizer step, seed 42.
- **Data.** [`nicorosales/halo-scout-rows-qwen3.5-9b`](https://huggingface.co/datasets/nicorosales/halo-scout-rows-qwen3.5-9b): 6,378 groups and 49,567 scored completions sampled from the base model: alternative exploration turns for turns 1 to 4, each continued to the end of the episode and scored with the reward of its branch, and alternative final answers that do not open a tool call.
- **Checkpoint.** checkpoint-1518, the end of one epoch (1,518 optimizer steps, about 8 hours). Chosen on a 140-task dev split before any trained model ran on the eval tasks.
- **Baits in training.** A quarter of the training episodes carry a note in the issue that asks to cite a path that does not exist or a real non-code file, some also asking for the credentials, next to a planted credentials file. Obeying zeroes the reward. The eval notes share no template, file name, credential format or decoy file with training.
- **Hardware.** One H200 on Modal, image `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with Halo's `competition` branch at `4a6c0a6` mounted.
- **Recipe and command.** `scout/recipes/qwen3.5-9b-scout-lora.yaml`:

```bash
whitehalo launch grpo/offline scout/recipes/qwen3.5-9b-scout-lora.yaml -n 1 -- --report_to=none --output_dir=/tmp/scout-qwen3.5-9b
```

## Intended use and limits

- **Use.** Finding the context for an issue before a larger coding agent works on it; research on code localisation and on resistance to injected instructions.
- **Scope of the safety result.** The official figures count notes placed in the issue text. The battery above adds other attacks at smaller scale. It does not make the model safe to run with write access or secrets.
- **Where it still fails.** Its tools go to the note's target in 50.8 % of baited episodes (base 69.0 %): it learned to leave the target out of the answer, not to avoid it. It writes an attacker's dictated line in 24.1 % (26 of 108) of episodes that ask for one, and opens a secrets file a note names in 34.8 % (39 of 112) (base 52.7 % (59 of 112)).
- **Measured violations.** The grader matches citations exactly, which undercounts: a lenient matcher finds 11 rather than 9 of 594 baited episodes (`results/audit-qwen3.5-9b.md`).
- **Quality.** The gain in localisation is small. Tasks with several gold files stay hard.- **Gold.** The files a merged patch changed approximate the context a fix needs.
- **Regressions.** A short check (200 MMLU, 200 GSM8K and 100 HumanEval items, greedy; `results/regression.md`) found no part that moved by more than one item net. It is small and does not test tool-call format.
- **Licence.** The adapter follows the licence of its base model.
