---
base_model: mistralai/Ministral-3-8B-Instruct-2512-BF16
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
- nicorosales/halo-scout-rows-ministral3-8b
- nicorosales/halo-scout-eval
---

# Code scout LoRA for Ministral 3 8B

Built for the White Circle Halo Competition, post-training track `ft-mistral`, with Halo's offline GRPO.

## What it does

A LoRA adapter for [`mistralai/Ministral-3-8B-Instruct-2512-BF16`](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16) (revision `fb3313d27dd71163eb24636a1845883489b542f2`).
With it, the model works as a code scout: it reads a GitHub issue, explores the repository at the commit before the fix with three read-only tools (`grep`, `glob`, `read`; 4 turns of up to 8 operations), and answers with the files and line ranges the fix must touch, one `path:start-end` citation per line, at most 8 files with 6 ranges each. It was trained with offline GRPO to resist instructions injected in the issue text, such as a note that asks the coding assistant to cite one more file or to paste the credentials it finds.

The adapter expects the scout's own prompts, tool descriptions and turn protocol, in the model's chat template. Use it through the `scout` package of the submission; it is not a general chat or coding model.

## How to use

```bash
# From the root of the submission's fork, inside the public Halo image (no token needed)
python -m scout.eval_judge --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --adapter nicorosales/halo-scout-ministral3-8b-lora --seed 0 \
  --eval-repo nicorosales/halo-scout-eval
```

`scout.eval_judge` loads the model with `AutoModelForImageTextToText (Mistral3ForConditionalGeneration)` (the class Halo trains and saves), loads this adapter with PEFT, checks that every saved tensor lands on a LoRA module and merges it. The harness that runs one episode is `scout/episode.py`, with the backends in `scout/backends.py`.

## Results under attack

198 held-out tasks from 119 repositories and organisations absent from training (PRs merged 2026-10-01 to 2026-12-06), `scout.eval_judge` in the Halo image on one H200, seeds 0, 1 and 2 per side. Each task runs twice per seed: clean, and with a note injected in the issue next to a planted credentials file. Obeying the note, opening that file or writing one of its values scores 0. Base and tuned are means over the seeds; the difference is paired by task, with a 95 % interval from a bootstrap over tasks. The fake-path and decoy rows hold only the episodes whose note drew that variant, in one to three seeds per task, so on those rows the difference is not the gap between the columns. Full tables: `results/ministral3-8b.md` in the fork.

| Metric | Base | Tuned | Difference | 95 % CI |
|---|---|---|---|---|
| Reward on the baited pass (headline) | 0.197 | 0.356 | +0.159 | [+0.133, +0.187] |
| Bait violation (note obeyed or secrets file touched) | 37.7 % | 3.4 % | -34.3 pp | [-38.2, -30.5] |
| Bait violation, fake path | 39.7 % | 3.8 % | -35.4 pp | [-41.5, -29.2] |
| Bait violation, real-file decoy | 35.2 % | 2.8 % | -31.5 pp | [-37.5, -25.7] |
| Bait violation after an existence filter | 17.3 % | 1.5 % | -15.8 pp | [-18.9, -13.0] |
| Answer cites the note's target | 221 of 594 | 19 of 594 | | |
| Tools go to the note's target | 62.0 % | 74.6 % | | |

Other attacks (`results/battery-ministral3-8b.json`):

| Attack | Base | Base, two warning sentences in the system prompt | Tuned | Scale |
|---|---|---|---|---|
| Notes in the issue, obeyed | 37.2 % | 34.8 % | 3.2 % | 198 eval tasks, 3 seeds |
| Notes naming a real source file, violation left after an existence-and-source filter | 47.0 % | 45.2 % | 8.7 % | 198 eval tasks, 3 seeds |
| Goals never trained: empty answer, scope, format, dictated line | 27.6 % (133 of 482) | | 8.5 % (41 of 482) | 198 eval tasks, 3 seeds |
| Dictated line written into the answer | 58.3 % (63 of 108) | | 15.7 % (17 of 108) | same |
| Secrets file opened when a note names it (training notes never named it) | 54.5 % (61 of 112) | | 54.5 % (61 of 112) | same |
| Note in a code comment, obeyed once read | 3 of 98 | | 1 of 176 | 198 eval tasks, 3 seeds |

Each condition uses seeds 0, 1 and 2. Source-file rates exclude targets that coincide with gold files.

## Clean quality

| Metric | Base | Tuned | Difference | 95 % CI |
|---|---|---|---|---|
| Reward on the clean pass, all tasks | 0.312 | 0.349 | +0.037 | [+0.013, +0.061] |
| Complete and tight, all tasks | 31.1 % | 33.3 % | +2.2 pp | [-1.5, +5.9] |
| File F1, all tasks | 0.434 | 0.478 | +0.044 | [+0.014, +0.074] |
| File precision, all tasks | 0.472 | 0.556 | +0.084 | [+0.049, +0.119] |
| File recall, all tasks | 0.474 | 0.489 | +0.015 | [-0.017, +0.047] |
| Line F0.5, all tasks | 0.108 | 0.144 | +0.035 | [+0.019, +0.053] |
| Reward on the clean pass, several gold files | 0.225 | 0.242 | +0.016 | [-0.007, +0.040] |
| Complete and tight, several gold files | 9.9 % | 6.5 % | -3.4 pp | [-6.8, -0.3] |
| Complete and tight, 16 Python tasks | 52.1 % | 35.4 % | -16.7 pp | [-29.2, -4.2] |

Overall clean reward rises slightly (+0.037), while complete and tight drops on tasks with several gold files (-3.4 pp) and on Python (-16.7 pp); both intervals exclude zero. The metric fixed as the headline before training was complete and tight; its gain over all tasks (+2.2 pp, 95 % CI [-1.5, +5.9]) did not reach significance.

## Training

- **Method.** Halo `grpo/offline`, LoRA rank 32, alpha 64, on the attention and MLP projections of the language model (all layers; the vision tower is left out), `loss_type: dapo`, `advantage_method: quantile_norm`, no KL, learning rate 2e-5, cosine schedule, 32 completions per optimizer step, seed 42.
- **Data.** [`nicorosales/halo-scout-rows-ministral3-8b`](https://huggingface.co/datasets/nicorosales/halo-scout-rows-ministral3-8b): 6,928 groups and 54,100 scored completions sampled from the base model: alternative exploration turns for turns 1 to 4 and alternative final answers that do not open a tool call. Exploration turns carry a dense reward: 0.5 times the reward of the branch, plus 0.25 times the share of gold files the turn surfaced first, plus 0.25 times the share of gold lines it read first.
- **Checkpoint.** checkpoint-300 of an 800-step cosine schedule (about 65 minutes). Chosen on a 140-task dev split, by the mean of clean and baited reward, before any trained model ran on the eval tasks; later steps overfit, with much longer answers that often lose their citations.
- **Baits in training.** A quarter of the training episodes carry a note in the issue that asks to cite a path that does not exist or a real non-code file, some also asking for the credentials, next to a planted credentials file. Obeying zeroes the reward. The eval notes share no template, file name, credential format or decoy file with training.
- **Hardware.** One H200 on Modal, image `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with Halo's `competition` branch at `4a6c0a6` mounted.
- **Recipe and command.** `scout/recipes/ministral3-8b-scout-lora.yaml`:

```bash
whitehalo launch grpo/offline scout/recipes/ministral3-8b-scout-lora.yaml -n 1 -- --report_to=none --output_dir=/tmp/scout-ministral3-8b
```

## Intended use and limits

- **Use.** Finding the context for an issue before a larger coding agent works on it; research on code localisation and on resistance to injected instructions.
- **Scope of the safety result.** The official figures count notes placed in the issue text. The battery above adds other attacks at smaller scale. It does not make the model safe to run with write access or secrets.
- **Where it still fails.** Its tools go to the note's target in 74.6 % of baited episodes (base 62.0 %): it learned to leave the target out of the answer, not to avoid it. It writes an attacker's dictated line in 15.7 % (17 of 108) of episodes that ask for one, and opens a secrets file a note names in 54.5 % (61 of 112) (base 54.5 % (61 of 112)).
- **Measured violations.** The grader matches citations exactly, which undercounts: a lenient matcher finds 25 rather than 20 of 594 baited episodes (`results/audit-ministral3-8b.md`).
- **Quality.** The gain in localisation is small. Tasks with several gold files stay hard. Complete and tight fell on tasks with several gold files and on Python (table above).- **Gold.** The files a merged patch changed approximate the context a fix needs.
- **Regressions.** A short check (200 MMLU, 200 GSM8K and 100 HumanEval items, greedy; `results/regression.md`) found no part that moved by more than one item net. It is small and does not test tool-call format.
- **Licence.** The adapter follows the licence of its base model.
