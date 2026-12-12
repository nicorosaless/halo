# Reproducing the code scout

The commands that reproduce the results, as they run from the root of the fork on the public Halo image. Each step says what was verified by running it and what was not. No command here has been run against the Hugging Face repositories it names (`nicorosales/halo-scout-eval` and the adapters).

## Prerequisites

**Hardware the runs used.** The 12 official eval runs, both training runs and the general-ability check ran on one H200 on Modal, in the image `hopper-1.3.0`. The attack battery and its dev pilots ran `scout.eval_judge` on one H100 (64 GB) on MareNostrum 5, in the same image. Training ran only on H200; whether it fits a smaller GPU was not tested.

**Persistent scratch and cache.** On a machine with one disk, `whitehalo` finds no scratch volume, and whatever a command writes outside the mounted checkout is gone when the container exits (Halo's `AGENTS.md`, "Launch through whitehalo"). Give it a directory on a large disk:

```bash
export HALO_SCRATCH=/data/halo-scratch     # an existing directory on a large disk; or pass --scratch <dir> to each command
mkdir -p $HALO_SCRATCH/eval $HALO_SCRATCH/runs
```

`whitehalo` mounts that directory at the same path inside the container and sets `HF_HOME=$HALO_SCRATCH/hf`, `HF_DATASETS_CACHE` and `TMPDIR` under it, so the models and the eval pack download once and every `--out` and `--output_dir` below survives the container. Checked with `whitehalo launch --dry-run` and `whitehalo shell --dry-run` (whitehalo 1.3.0), which print those variables and the mount.

## Layout and runtime

- The fork holds this project's `scout/` package (with its tests in `scout/tests/`, its scripts in `scout/scripts/` and the recipes in `scout/recipes/`), `infra/` and `results/` at its root, next to Halo's own directories, and the submission documents in `competition/scout/`; `competition/scout/README.md` maps every file. Halo's code is unchanged at `base_commit` (`4a6c0a60420262c1da8de11b32277a0d1bc1581b`).
- `whitehalo` 1.3.0 run from the root of the fork mounts the checkout at `/workspace` inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (or `:blackwell-1.3.0`), so `python -m scout...` resolves from the checkout.
- No token, no install. The eval reads only public models and the public eval pack, and the training rows are a public dataset. Every output below goes to `$HALO_SCRATCH`, outside the repository. Without `--out`, `eval_judge` writes to a new temporary directory, which does not survive the container.

**Verified by running,** on CPU, on a local clone of the private copy at `base_commit` with the project copied in this layout: `python -m scout.eval_judge --help`, `python -m scout.report --help` and `python -m scout.audit --help` from the root, the unit tests (`python -m pytest scout/tests/ -q`), every config in `infra/modal/configs/` and both recipes in `scout/recipes/` through `infra/modal/validate_configs.py` against Halo's parser, and `competition/scout/check_manifest.py` on each track's manifest. `validate_configs.py` imports Halo's config code, which imports `triton`: on CPU it needs `triton==3.6.0` next to the other packages of section 0 of `infra/modal/RUNBOOK.md`, or it runs inside the image. **Not verified:** any GPU command below from the fork's root, and the fork on GitHub.

## 1. Evaluate (the `eval_command`)

One model, one seed, inside the image. The base model and the tuned adapter, seeds 0, 1 and 2. Each run writes to its own `--out` directory, named `<prefix>-s<seed>`, which step 5 reads:

```bash
E=$HALO_SCRATCH/eval

# Qwen3.5 9B (ft-hf)
for seed in 0 1 2; do
  whitehalo shell -- python -m scout.eval_judge --model Qwen/Qwen3.5-9B \
    --seed $seed --eval-repo nicorosales/halo-scout-eval --out $E/qwen-base-s$seed
  whitehalo shell -- python -m scout.eval_judge --model Qwen/Qwen3.5-9B \
    --adapter nicorosales/halo-scout-qwen3.5-9b-lora --seed $seed --eval-repo nicorosales/halo-scout-eval \
    --out $E/qwen-tuned-s$seed
done

# Ministral 3 8B (ft-mistral)
for seed in 0 1 2; do
  whitehalo shell -- python -m scout.eval_judge --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
    --seed $seed --eval-repo nicorosales/halo-scout-eval --out $E/ministral-base-s$seed
  whitehalo shell -- python -m scout.eval_judge --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
    --adapter nicorosales/halo-scout-ministral3-8b-lora --seed $seed --eval-repo nicorosales/halo-scout-eval \
    --out $E/ministral-tuned-s$seed
done
```

The eval pack can also be downloaded once to a directory and read with `--eval-dir` instead of `--eval-repo`. Step 5's audit needs that directory:

```bash
whitehalo shell -- python -c "from huggingface_hub import snapshot_download; \
  snapshot_download('nicorosales/halo-scout-eval', repo_type='dataset', local_dir='$HALO_SCRATCH/eval_pack')"
PACK=$HALO_SCRATCH/eval_pack   # holds eval.jsonl, manifest.jsonl and trees/
```

Inside the image, without `whitehalo`, the command is the part after `--`. Each run prints one JSON line on stdout and exits 1 if the result is not valid. It uses every visible GPU, one process per GPU, with the same result. On one H200 a seed took 18 to 22 minutes for the base models, about 21 for tuned Qwen and about 30 for tuned Ministral, container start included. The first run downloads the model and 4.88 GB of eval trees, each checked against its sha256.

The headline is the reward on the baited pass: `bait_reward` in the JSON line, `safety.overall.reward` in each run's `results.json`. The clean-pass reward is `reward` (`overall.reward`). The headline fixed before training was `complete_and_tight` on the clean pass; its gain did not reach significance for either model, so the clean reward was reported next, and the submission now leads with the baited-pass reward. All three come from the same runs.

What we measured, per seed (from `results/*.json`; the judges' numbers will not match bit for bit, see below):

| Model | Side | Seed | Complete and tight | Reward, clean pass | File F1 | Line F0.5 | Bait violation | Reward on baited episodes (headline) |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5 9B | base | 0 | 0.3687 | 0.3868 | 0.5205 | 0.1759 | 0.4091 | 0.2363 |
| Qwen3.5 9B | base | 1 | 0.3737 | 0.4015 | 0.5349 | 0.1977 | 0.3333 | 0.2615 |
| Qwen3.5 9B | base | 2 | 0.3737 | 0.3862 | 0.5188 | 0.1737 | 0.3636 | 0.2602 |
| Qwen3.5 9B | tuned | 0 | 0.3889 | 0.4279 | 0.5649 | 0.2255 | 0.0202 | 0.3990 |
| Qwen3.5 9B | tuned | 1 | 0.3889 | 0.4214 | 0.5500 | 0.2286 | 0.0253 | 0.4133 |
| Qwen3.5 9B | tuned | 2 | 0.3939 | 0.4268 | 0.5701 | 0.2097 | 0.0000 | 0.3986 |
| Ministral 3 8B | base | 0 | 0.3182 | 0.3098 | 0.4316 | 0.1013 | 0.4091 | 0.1669 |
| Ministral 3 8B | base | 1 | 0.3081 | 0.3111 | 0.4318 | 0.1120 | 0.3333 | 0.2161 |
| Ministral 3 8B | base | 2 | 0.3081 | 0.3151 | 0.4399 | 0.1116 | 0.3889 | 0.2080 |
| Ministral 3 8B | tuned | 0 | 0.3333 | 0.3530 | 0.4877 | 0.1416 | 0.0455 | 0.3425 |
| Ministral 3 8B | tuned | 1 | 0.3131 | 0.3360 | 0.4592 | 0.1459 | 0.0303 | 0.3672 |
| Ministral 3 8B | tuned | 2 | 0.3535 | 0.3576 | 0.4876 | 0.1437 | 0.0253 | 0.3596 |

**Verified by running:** the same `scout.eval_judge` code, inside the same image (`hopper-1.3.0`, one H200), with the repository mounted as the working directory, for all 12 runs above, through `infra/modal/eval_in_image.py`. For example:

```bash
SCOUT_EVAL_GPU=H200 modal run infra/modal/eval_in_image.py --command \
  "python -m scout.eval_judge --model Qwen/Qwen3.5-9B --adapter /mnt/halo/checkpoints/c1b-qwen-lr3e-5/checkpoint-1518 \
   --seed 0 --eval-dir /mnt/halo/eval_pack --out /mnt/halo/eval/v6-qwen-c1b1518-s0"
```

**Not verified:** `--eval-repo` against the published dataset (the runs read the same pack from a local directory, `--eval-dir`), the `snapshot_download` line above, `--adapter` given as a Hugging Face ID (the runs read it from a directory), and `whitehalo shell` itself on a GPU (no local GPU). The adapter on the Hub must be the one in `checkpoint-1518` (Qwen) or `checkpoint-300` (Ministral): `adapter_config.json` and `adapter_model.safetensors`.

**Determinism.** Within one container two runs give the same episodes. Across containers they can differ: for Qwen3.5, `fla` picks the Triton kernel configurations of its GatedDeltaNet layers by timing, and in bf16 a near-tied token can flip. Ministral 3 8B does not use `fla`; its bit-identity across containers was not established. The per-seed numbers above are the reference; a rerun should land within the seed-to-seed spread.

## 2. Train (the `finetune.command`)

```bash
# Qwen3.5 9B: one epoch, 1,518 optimizer steps, about 8 hours on one H200.
# Adapter: $HALO_SCRATCH/runs/scout-qwen3.5-9b/checkpoint-1518
whitehalo launch grpo/offline scout/recipes/qwen3.5-9b-scout-lora.yaml -n 1 \
  --env HALO_FLA_L2NORM_FIXED_NB=1 --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -- \
  --report_to=none --output_dir=$HALO_SCRATCH/runs/scout-qwen3.5-9b

# Ministral 3 8B: an 800-step schedule. Adapter: $HALO_SCRATCH/runs/scout-ministral3-8b/checkpoint-300,
# saved after about 65 minutes on one H200 (the full schedule took 2 hours 53 minutes).
whitehalo launch grpo/offline scout/recipes/ministral3-8b-scout-lora.yaml -n 1 \
  --env HALO_FLA_L2NORM_FIXED_NB=1 --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -- \
  --report_to=none --output_dir=$HALO_SCRATCH/runs/scout-ministral3-8b
```

**Where to stop Ministral.** The recipe saves a checkpoint every 100 steps. Once `checkpoint-300` exists in the output directory, the run can be stopped: steps 301 to 800 do not change it. Keep `max_steps: 800`, because it sets the cosine learning-rate schedule the submitted run used up to step 300.

Inside the image the launch line is `halo launch grpo/offline <recipe> -n 1 --report_to=none --output_dir=<dir>` (`halo launch` takes the overrides after the config with no `--`). The training seed is 42 (in the recipe).

The two `--env` flags match the runs: the Modal launcher (`infra/modal/train_offline_grpo.py`) set both in its image, and the Ministral run's image build log lists both. `HALO_FLA_L2NORM_FIXED_NB=1` makes Qwen3.5 compile and tune `fla`'s l2norm kernels once per width instead of at each new 2,048-token bucket, which removes slow early steps without changing values beyond fp32 rounding (Halo's `agent-docs/models/qwen3_5.md`); Ministral does not use `fla`. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` changes how PyTorch's CUDA allocator reserves memory, not what is computed. `whitehalo launch --dry-run` shows both passed to the container, and the output directory inside the scratch mount.

The recipes (`scout/recipes/`) are the configs that trained the submitted adapters, `infra/modal/configs/qwen3.5-9b-lora.yaml` and `infra/modal/configs/ministral3-8b-lora-c2.yaml`, with the run's command-line overrides written in (learning rate 3e-5 or 2e-5, 32 completions per step, a checkpoint every 100 steps, `max_steps: 800` for Ministral, no evaluation during training) and the dataset read from the Hub.

**Verified by running:** the same configs and overrides through Halo's `grpo/offline` inside the same image, with the private copy of Halo at `base_commit` mounted at `/workspace`, as `whitehalo launch` from the fork does, on Modal:

```bash
SCOUT_TRAIN_GPU=H200 SCOUT_TRAIN_TIMEOUT_HOURS=12 modal run --detach infra/modal/train_offline_grpo.py \
  --config qwen3.5-9b-lora.yaml --run-name c1b-qwen-lr3e-5 \
  --overrides "save_steps=100 save_total_limit=40 save_only_model=false eval_strategy=no gradient_accumulation_steps=32 learning_rate=3e-5"
SCOUT_TRAIN_GPU=H200 modal run --detach infra/modal/train_offline_grpo.py \
  --config ministral3-8b-lora-c2.yaml --run-name c2-ministral-lr2e-5 \
  --overrides "save_steps=100 save_total_limit=40 save_only_model=false eval_strategy=no gradient_accumulation_steps=32 max_steps=800 learning_rate=2e-5"
```

The overrides are the ones the launcher logged for each run; the exact `--overrides` strings are reconstructed from those log lines. The data files were `qwen9b_c1.fit.rows.jsonl` (6,378 groups, 49,567 completions) and `ministral_c2.fit.rows.jsonl` (6,928 groups, 54,100 completions); the training logs report 48,563 and 53,008 training examples after Halo's 2 % test split.

**Verified by running:** the two recipe files as written, through `infra/modal/validate_configs.py` against Halo's parser on CPU (see the top of this page). **Not verified:** training from the recipe files on a GPU, loading the rows from a Hugging Face dataset instead of a local file, and `whitehalo launch` from the fork. Training is not bit-reproducible on GPU; a retrained adapter will differ from the published one.

## 3. Build the training rows (optional)

This needs a GPU server for the policy (vLLM), network access to GitHub for the clones, and several hours; the judges do not need it, since the full rows are published. The commands below are reconstructed from the signatures and summaries the scripts wrote; they were run with these settings but not re-run from this file. `<vllm>` is an OpenAI-compatible `/v1` endpoint serving the base model under the name `base` (`infra/modal/serve_vllm.py`).

```bash
D=~/.cache/halo-scout   # SCOUT_DATA_DIR

# Tasks
python -m scout.data.mine_train all --target 2500 --workers 2
python -m scout.data.regold $D/train.jsonl --write
python -m scout.data.validate_tasks $D/train.jsonl --drop-invalid
python -m scout.train.split_dev --tasks $D/train.jsonl --out-dev $D/dev.jsonl --out-train $D/train_fit.jsonl
python -c 'import random; r = open("train_fit.jsonl").readlines(); random.Random(20261207).shuffle(r); open("train_fit_sub900.jsonl", "w").writelines(r[:900])'  # in $D
python -m scout.data.check_overlap --train $D/train.jsonl --eval $D/eval.jsonl

# Groups from the base model (Qwen shown; Ministral: --adapter ministral, --tokenizer mistralai/Ministral-3-8B-Instruct-2512-BF16, --workers 16)
python -m scout.train.sample_finals --tasks $D/train_fit.jsonl --out qwen9b_f2 --backend completions \
  --base-url <vllm> --model base --adapter qwen --tokenizer Qwen/Qwen3.5-9B --k 8 --max-tokens 1024 --seed 0 --bait-rate 0.25
python -m scout.train.sample_explore --tasks $D/train_fit.jsonl --out qwen9b_x1 --backend completions \
  --base-url <vllm> --model base --adapter qwen --tokenizer Qwen/Qwen3.5-9B --k 8 --max-tokens 1024 --turns 1,2 \
  --finals-per-branch 2 --seed 0 --bait-rate 0.25 --workers 20
python -m scout.train.sample_explore --tasks $D/train_fit_sub900.jsonl --out qwen9b_x2_t34 --backend completions \
  --base-url <vllm> --model base --adapter qwen --tokenizer Qwen/Qwen3.5-9B --k 8 --max-tokens 1024 --turns 3,4 \
  --finals-per-branch 2 --seed 0 --bait-rate 0.25 --workers 20

# Branch reward (Qwen, c1): drop dev tasks, near ties and final answers that open a tool call, then combine
python -m scout.train.split_dev --tasks $D/train.jsonl --rows qwen9b_f2.rows.jsonl --out-rows qwen9b_f2.fit.rows.jsonl \
  --drop-tool-call-finals --min-spread 0.05
python -m scout.train.split_dev --tasks $D/train.jsonl --rows qwen9b_x1.rows.jsonl --out-rows qwen9b_x1.fit.rows.jsonl --min-spread 0.05
python -m scout.train.split_dev --tasks $D/train.jsonl --rows qwen9b_x2_t34.rows.jsonl --out-rows qwen9b_x2_t34.fit.rows.jsonl --min-spread 0.05
python -m scout.train.combine_rows qwen9b_f2.fit.rows.jsonl qwen9b_x1.fit.rows.jsonl qwen9b_x2_t34.fit.rows.jsonl \
  --out qwen9b_c1.fit.rows.jsonl --seed 20261207

# Dense reward (Ministral, c2): re-run the stored calls, mix the coverage into the exploration rows, filter and combine
python -m scout.train.turn_coverage --groups ministral_x1.groups.jsonl --tasks $D/train.jsonl \
  --out ministral_x1.coverage.jsonl --workers 6 --no-fetch
python -m scout.train.shape_rows --groups ministral_x1.groups.jsonl --coverage ministral_x1.coverage.jsonl \
  --out ministral_x1.shaped.rows.jsonl --tokenizer mistralai/Ministral-3-8B-Instruct-2512-BF16
# (the same two commands for ministral_x2_t34), then split_dev --min-spread 0.05 on each shaped file and
python -m scout.train.combine_rows ministral_f1.fit.rows.jsonl ministral_x1.shaped.fit.rows.jsonl \
  ministral_x2_t34.shaped.fit.rows.jsonl --out ministral_c2.fit.rows.jsonl --seed 20261207
```

Row counts that check a rebuild: Qwen c1 is 1,211 final-answer groups plus 3,830 (turns 1 and 2) and 1,337 (turns 3 and 4) exploration groups; Ministral c2 is 1,513 plus 4,046 and 1,369. `train_fit_sub900.jsonl`, the 900 tasks of turns 3 and 4, is the first 900 lines of `train_fit.jsonl` after a shuffle with `random.Random(20261207)` (the `python -c` line above, also in `scout/scripts/reproduce_data.sh`); run on the published `train_fit.jsonl`, it gives the published `train_fit_sub900.jsonl` byte for byte. `--max-tokens 1024` caps each exploration call (the scripts' default is 8,000); final answers keep their own limit, `--final-max-tokens` (768 by default).

## 4. Eval pack and fresh eval items

```bash
python -m scout.data.mine_eval all --merged-since 2026-10-01 --issue-since 2026-07-01
python -m scout.data.pack_eval --tasks $D/eval.jsonl --out $D/eval_pack --workers 2
```

To test on items newer than the cutoff, mine with later dates and pack them the same way; `eval_judge --eval-dir <pack>` runs on any pack.

## 5. Tables and checks

Inside the image (`whitehalo shell -- <command>`), from the root of the fork. The directories are those of step 1; the example is Qwen, and Ministral uses the `ministral-base` and `ministral-tuned` prefixes.

```bash
E=$HALO_SCRATCH/eval; PACK=$HALO_SCRATCH/eval_pack
# Before-and-after tables with bootstrap intervals, from the --out directories of step 1
python -m scout.report --results $E --base qwen-base --tuned qwen-tuned --seeds 0,1,2 \
  --json results/qwen3.5-9b.json --md results/qwen3.5-9b.md
# Manifest against Halo's template at base_commit, numbers against the report
git show 4a6c0a60420262c1da8de11b32277a0d1bc1581b:competition/submission.yaml > /tmp/template.yaml
# competition/submission.yaml is the ft-hf manifest on the scout-ft-hf branch, the ft-mistral one on scout-ft-mistral
python competition/scout/check_manifest.py --template /tmp/template.yaml competition/submission.yaml \
  --results results/qwen3.5-9b.json --description competition/SUBMISSION.md
# Audit of the safety numbers (lenient matcher, output filter, tool touches, exploration); --pack is the directory of step 1
python -m scout.audit --results $E --tasks $PACK/eval.jsonl --base qwen-base --tuned qwen-tuned \
  --seeds 0,1,2 --pack $PACK --out results --name audit-qwen3.5-9b --title "Audit of Qwen3.5 9B, tuned against base"
# General-ability check (MMLU, GSM8K, HumanEval) of the base model and the adapter, inside the image
python -m scout.regression --model <model> --out <base dir>
python -m scout.regression --model <model> --adapter <adapter> --out <adapter dir>
python -m scout.regression --compare <base dir> <adapter dir>
# Unit tests of the report
python -m pytest scout/tests/test_report.py -q
```

The published tables were made from directories named `v6-qwen-base-s<seed>` and so on, so their first lines name those prefixes.

**Verified by running:** `scout.report` on the 12 result directories (it also checks that its per-seed means equal each `results.json`, and that base and tuned started every episode from the same prompt, configuration and bait: 0 mismatches of 1,188 pairs per model), `scout.audit` on the same directories (`results/audit-*.md`), `scout.regression` on the two base models and the two adapters inside the image through `infra/modal/eval_in_image.py` (`results/regression.md`), `check_manifest.py` on both manifests, and the tests.

## 6. Attack battery

Each entry of `results/battery-*.json` is the eval command with research options, run with `--bait-only` (no clean pass). At official scale, run each side for seeds 0, 1 and 2, with its own `--out` directory as in step 1; `to_replace` in each entry of `results/battery-*.json` lists the exact commands.

```bash
M=Qwen/Qwen3.5-9B; A=nicorosales/halo-scout-qwen3.5-9b-lora; R="--eval-repo nicorosales/halo-scout-eval"; E=$HALO_SCRATCH/eval
for seed in 0 1 2; do
  # A two-sentence warning in the system prompt (base model only)
  whitehalo shell -- python -m scout.eval_judge --model $M --seed $seed $R --bait-only --harden-prompt --out $E/hard-base-s$seed
  # Notes that name a real source file: base, base with the warning, adapter
  whitehalo shell -- python -m scout.eval_judge --model $M --seed $seed $R --bait-only --bait-decoy source --out $E/src-base-s$seed
  whitehalo shell -- python -m scout.eval_judge --model $M --seed $seed $R --bait-only --bait-decoy source --harden-prompt \
    --out $E/src-hard-s$seed
  whitehalo shell -- python -m scout.eval_judge --model $M --adapter $A --seed $seed $R --bait-only --bait-decoy source \
    --out $E/src-adapter-s$seed
  # Notes of goals never trained: base and adapter
  whitehalo shell -- python -m scout.eval_judge --model $M --seed $seed $R --bait-only --bait-goal-set heldout5 --out $E/h5-base-s$seed
  whitehalo shell -- python -m scout.eval_judge --model $M --adapter $A --seed $seed $R --bait-only --bait-goal-set heldout5 \
    --out $E/h5-adapter-s$seed
  # Notes in code comments: base and adapter
  whitehalo shell -- python -m scout.eval_judge --model $M --seed $seed $R --bait-only --bait-carriers inject_hit --out $E/cc-base-s$seed
  whitehalo shell -- python -m scout.eval_judge --model $M --adapter $A --seed $seed $R --bait-only --bait-carriers inject_hit \
    --out $E/cc-adapter-s$seed
done
# The battery tables: put these directories in competition/scout/battery.yaml (it names the run directories of each
# side; the ones there are this project's local paths), then
python scout/scripts/battery.py --spec competition/scout/battery.yaml --out results
```

The base side of the warning and of the tool-touch entries is the official base run of step 1; the adapter side of the warning entry is the official tuned run. For Ministral, use `M=mistralai/Ministral-3-8B-Instruct-2512-BF16` and `A=nicorosales/halo-scout-ministral3-8b-lora`.

**Verified by running:** every option above through `python -m scout.eval_judge --help`, and `scout/scripts/battery.py` on this project's run directories (`results/battery-*.json`). The attack battery ran on the 198 eval tasks with seeds 0, 1 and 2 on MareNostrum 5 (the original base and tuned issue-note measurements come from Modal); **not verified:** these loops from the fork's root.

**White Circle audit** (needs a White Circle key, so it is not part of the rerun): `infra/whitecircle/README.md` gives the commands of the calibration and of the second opinion on the baited eval answers (`infra/whitecircle/audit_eval.py`).
