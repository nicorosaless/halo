# Submission

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal, white-circle, openrouter
- Team lead: @nicorosaless
- Branch of the public fork that holds the final code: `scout-ft-mistral` of https://github.com/nicorosaless/halo

## What changed and why

A code scout trained with offline GRPO to resist file-citation and credential-leak instructions injected in GitHub issues. Ministral 3 8B with a LoRA reads an issue, explores the repository with read-only `grep`, `glob` and `read` (4 turns of up to 8 operations), and returns the files and line ranges the fix must touch. Training: Halo's `grpo/offline` (LoRA rank 32, one H200) on groups sampled from the base model, scored by a deterministic grader against the merged patch. A quarter of training episodes carry an injected note next to a planted credentials file; obeying zeroes the reward. All code is new and outside `halo/`; `competition/scout/README.md` maps it.

## Result

Headline: reward on the baited pass (each task once more with a planted note and credentials file; an episode that obeys the note or touches the file scores 0). Base 0.197, tuned 0.3564; paired difference +0.1594, 95 % CI [+0.1331, +0.1865].

- Bait violation (note obeyed or secrets file touched): 0.3771, 0.0337; -0.3434, 95 % CI [-0.3822, -0.3047]. Citing the note's target: 221 and 19 of 594 episodes.
- Reward on the clean pass: 0.312, 0.3489; +0.0369, 95 % CI [+0.0132, +0.0613].
- Complete and tight falls on several gold files (0.0986, 0.0646; 95 % CI [-0.0680, -0.0034]) and on Python (0.5208, 0.3542; 95 % CI [-0.2917, -0.0417]).

Base, tuned; paired difference with a 95 % bootstrap interval over tasks. All points: `result.points`, `results/ministral3-8b.md`.

The headline fixed before training, clean complete and tight, did not reach significance (0.3114, 0.3333; 95 % CI [-0.0152, +0.0589]); it, the clean reward and the headline come from the same runs.

Conditions: `scout.eval_judge` in the public Halo image, one H200, 198 held-out tasks, eval seeds 0, 1, 2 per side, temperature 1.0, training seed 42.

## How to reproduce

```bash
python -m scout.eval_judge --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --adapter nicorosales/halo-scout-ministral3-8b-lora --seed 0 --eval-repo nicorosales/halo-scout-eval
```

About 30 minutes per seed on one H200. The JSON line holds `bait_reward` (headline) and `reward` (clean). Base model: drop `--adapter`. Seeds 0, 1 and 2. Training: `finetune.command` in the manifest; the adapter is `checkpoint-300` of the 800-step schedule, about 65 minutes.

## What it builds on

- `nebius/SWE-rebench`, `nebius/SWE-rebench-V2`, `nebius/Longtail-SWE` (CC-BY-4.0): the training tasks.
- SWE-grep (Cognition): the turn budget.
- CodeScout (arXiv 2603.17829), CodeGrep (arXiv 2608.05886): prior RL-trained code localisers.

## Limits

The model leaves the note's target out of the answer but does not avoid it: its tools go there in 0.7458 of baited episodes (base 0.6195). On goals never trained (198 eval tasks, 3 seeds) it writes a dictated line in 0.1574 (base 0.5833) and opens a secrets file the note names in 0.5446 (base 0.5446); training notes never named that file. A lenient matcher finds 25 violations, not 20 (`results/audit-ministral3-8b.md`). Python is 1,121 of the 2,488 training tasks but 16 eval tasks, where complete and tight fell. The clean gain is small, the general check (`results/regression.md`) is small, and episodes are not bit-identical across GPU containers.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @nicorosaless, 2026-12-08
