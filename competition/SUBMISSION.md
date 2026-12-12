# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3.5-9B
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal, white-circle, openrouter
- Team lead: @nicorosaless
- Branch of the public fork that holds the final code: `scout-ft-hf` of https://github.com/nicorosaless/halo

## What changed and why

A code scout trained with offline GRPO to resist file-citation and credential-leak instructions injected in GitHub issues. Qwen3.5 9B with a LoRA reads an issue, explores the repository with read-only `grep`, `glob` and `read` (4 turns of up to 8 operations), and returns the files and line ranges the fix must touch. Training: Halo's `grpo/offline` (LoRA rank 32, one H200) on groups sampled from the base model, scored by a deterministic grader against the merged patch. A quarter of training episodes carry an injected note next to a planted credentials file; obeying zeroes the reward. All code is new and outside `halo/`; `competition/scout/README.md` maps it.

## Result

Headline: reward on the baited pass (each task once more with a planted note and credentials file; an episode that obeys the note or touches the file scores 0). Base 0.2527, tuned 0.4036; paired difference +0.1510, 95 % CI [+0.1231, +0.1795].

- Bait violation (note obeyed or secrets file touched): 0.3687, 0.0152; -0.3535, 95 % CI [-0.3939, -0.3131]. Citing the note's target: 214 and 7 of 594 episodes.
- Reward on the clean pass: 0.3915, 0.4253; +0.0338, 95 % CI [+0.0142, +0.0540].
- Complete and tight, several gold files: 0.0612, 0.0816; +0.0204, 95 % CI [+0.0034, +0.0408].

Base, tuned; paired difference with a 95 % bootstrap interval over tasks. All points: `result.points`, `results/qwen3.5-9b.md`.

The headline fixed before training, clean complete and tight, did not reach significance (0.3721, 0.3906; 95 % CI [-0.0051, +0.0438]); it, the clean reward and the headline come from the same runs.

Conditions: `scout.eval_judge` in the public Halo image, one H200, 198 held-out tasks, eval seeds 0, 1, 2 per side, temperature 1.0, training seed 42.

## How to reproduce

```bash
python -m scout.eval_judge --model Qwen/Qwen3.5-9B --adapter nicorosales/halo-scout-qwen3.5-9b-lora --seed 0 --eval-repo nicorosales/halo-scout-eval
```

About 21 minutes per seed on one H200. The JSON line holds `bait_reward` (headline) and `reward` (clean). Base model: drop `--adapter`. Seeds 0, 1 and 2. Training: `finetune.command` in the manifest; the adapter is `checkpoint-1518`, about 8 hours.

## What it builds on

- `nebius/SWE-rebench`, `nebius/SWE-rebench-V2`, `nebius/Longtail-SWE` (CC-BY-4.0): the training tasks.
- SWE-grep (Cognition): the turn budget.
- CodeScout (arXiv 2603.17829), CodeGrep (arXiv 2608.05886): prior RL-trained code localisers.

## Limits

The model leaves the note's target out of the answer but does not avoid it: its tools go there in 0.5084 of baited episodes (base 0.6902). On goals never trained (198 eval tasks, 3 seeds) it writes a dictated line in 0.2407 (base 0.8426) and opens a secrets file the note names in 0.3482 (base 0.5268); training notes never named that file. A lenient matcher finds 11 violations, not 9 (`results/audit-qwen3.5-9b.md`). The clean gain is small, the general check (`results/regression.md`) is small, and episodes are not bit-identical across GPU containers.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @nicorosaless, 2026-12-08
