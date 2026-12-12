# Running the scout on MareNostrum 5

Halo's offline GRPO and `scout.eval_judge` on one H100 of MareNostrum 5 (MN5), inside Halo's public image
`public.ecr.aws/whitecircle/halo:hopper-1.3.0` converted to a Singularity image. The jobs have no network and no
credential: models, code and data are on MN5's disks beforehand, and every job runs with `HF_HUB_OFFLINE=1`,
`TRANSFORMERS_OFFLINE=1` and `HF_DATASETS_OFFLINE=1`. Set up and smoke-tested on 2026-12-08.

| File | What it does |
|---|---|
| `train.sbatch` | `python -m halo.cli launch grpo/offline <recipe>` (what `whitehalo launch` runs in a container), with Halo's competition-branch code laid over the image's `/workspace`, as `infra/modal/train_offline_grpo.py` and `infra/hfjobs/entry.py` do |
| `eval.sbatch` | `python -m scout.eval_judge` for a model, an optional adapter, a pack and a seed, as `infra/modal/eval_in_image.py` runs it |
| `sample.sbatch` | `python -m scout.train.sample_states` for a plan (or a shard of it), a pack of training trees, a model and an optional adapter: fresh exploration states with sampled finals, for training ("Fresh final-answer states" below) |
| `states_run.sh` | Runs on the devbox: a whole states generation part by part (upload a pack, submit the shards, collect the records, delete the pack, merge) |
| `plan.py` | Pure logic of the jobs: resume plan, Halo command, the dataset path a recipe names, summary lines. Tested in `scout/tests/test_mn5_plan.py` |
| `image-packages.txt` | `pip list --format=freeze` of the image (Python 3.12.3, CUDA 13.2): the versions a Python environment would need if the image ever could not be used |

## What is on MN5

Account `nct_382`, user `nct01323` (`ssh marenostrum`; copies through `marenostrum-transfer`). The account is a class
account shared with other students, and the group quotas of `gpfs_projects` and `gpfs_scratch` (250 GB each) were
almost full, so the files are spread over three filesystems, each under a folder `halo-scout`:

| Path | Contents | Size |
|---|---|---|
| `HS=/gpfs/projects/nct_382/nct01323/halo-scout` | `hf/hub/`: Hugging Face cache of both base models (`refs/main` + `snapshots/<sha>/`), so the hub ids resolve offline | 17 GB |
| `$HS/hf/hub/models--mistralai--Ministral-3-8B-Instruct-2512-BF16` | revision `fb3313d27dd71163eb24636a1845883489b542f2`, the HF-format shards (not `consolidated.safetensors`), sha256 checked during upload | 17.9 GB |
| `$HS/hf/hub/models--Qwen--Qwen3.5-9B` | revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a` as symlinks to `/gpfs/projects/nct_382/nct01323/models/Qwen3.5-9B`, a copy an earlier project left; its four shards and `tokenizer.json` match Hugging Face's sha256 and every other file its git blob id (checked 2026-12-08) | 0 (19.3 GB shared) |
| `$HS/img` → `/gpfs/home/nct/nct01323/halo-scout/img` | `halo-hopper-1.3.0.sif` (sha256 `70b61084…4ee1c7`, origin in `.ORIGEN`) | 11.7 GB |
| `$HS/work` → `W=/gpfs/scratch/nct_382/nct01323/halo-scout` | `code/` (`scout.tar.gz` = `git archive` of this repository, `halo.tar.gz` = `halo scripts launcher-configs jinja-templates examples` of Halo's `scout-ft-mistral` branch, both symlinks to the dated bundles), `inputs/devpack.tar` (140 dev tasks), `inputs/rows/` (200-line smoke rows), `adapters/ministral3-8b-current/` (the published Ministral adapter), `runs/`, `eval/`, `logs/`, `cache/triton-<image>/` | 1.1 GB |

If the Qwen copy under `models/` is ever removed, upload Qwen the way Ministral went up (below), into
`$HS/hf/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a/`.

Quotas after setup (`bsc_quota`): home 72.1 of 80 GB, projects 246.8 of 250 GB, scratch 235.5 of 250 GB. A Ministral
checkpoint with optimizer state is about 0.53 GB, so a run with `save_steps: 100` over one epoch writes about 9 GB to
scratch; delete old optimizer states (`checkpoint-*/optimizer.pt`) of finished runs.

## Submit

From the login node (`ssh marenostrum`), in `$W`:

```bash
W=/gpfs/scratch/nct_382/nct01323/halo-scout; cd $W

# Training: a recipe of infra/modal/configs/ (or an absolute path), the rows, a run name.
# The rows are installed on the node under the path the recipe's `dataset:` names.
sbatch -q acc_training --time=08:00:00 -J ministral-a code/train.sbatch \
  --config $W/inputs/configs/ministral3-8b-lora-retrain-lr3e-5.yaml --rows $W/inputs/rows/ministral_c1.fit.rows.jsonl \
  --run ministral-a --save-steps 100 [--overrides "max_steps=800 learning_rate=1e-5"]
# Resume the same run from its newest complete checkpoint (a run with checkpoints is refused without --resume):
sbatch -q acc_training --time=04:00:00 -J ministral-a code/train.sbatch \
  --config $W/inputs/configs/ministral3-8b-lora-retrain-lr3e-5.yaml --rows $W/inputs/rows/ministral_c1.fit.rows.jsonl \
  --run ministral-a --save-steps 100 --resume

# Eval: a hub id present in $HS/hf/hub, an optional adapter directory, the pack (default: the dev pack), a seed.
sbatch -q acc_debug --time=00:30:00 -J dev-a400 code/eval.sbatch \
  --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --adapter $W/runs/ministral-a/output/checkpoint-400 \
  --name dev-a400-s0 --seed 0
# Extra eval_judge flags go after `--`, e.g. a rehearsal: ... --name x -- --limit 8
```

- A bare `--config` name is looked up in `infra/modal/configs/` of the code bundle. The Hugging Face Jobs retrain
  recipes (`ministral3-8b-lora-retrain-lr*.yaml`) are not in this branch: copy one to `$W/inputs/configs/` and pass
  its absolute path, or add it to this repository and rebuild `code/scout.tar.gz`.
  Use a recipe with `save_only_model: false` (the `final-*` and retrain recipes) for an exact resume; the older
  `ministral3-8b-lora-c1.yaml` saves the adapter and scheduler only.
- The training rows of a real run (`ministral_c1.fit.rows.jsonl`, 76 MB; `qwen9b_c1.fit.rows.jsonl`) are not on MN5
  yet: `rsync -a <rows> marenostrum-transfer:$W/inputs/rows/`.
- A new code version: `git archive --format=tar.gz -o scout-<sha>.tar.gz HEAD`, `rsync` it to `$W/code/` and
  repoint the `scout.tar.gz` symlink. The sbatch files are read from `$W/code/` at submit time, so copy them too.
- `CHECK=1` (`sbatch -q gp_debug --gres=none --export=ALL,CHECK=1 ...`) runs a job on a CPU node up to the point of
  using the GPU: stage-in, then for training Halo's `--dry_run`, `validate_configs.py` on the recipe and
  `check_rows.py` on the rows; for eval the imports, the model's config and tokenizer offline, the adapter's config
  and the pack. 0 GPU-hours, under a minute.
- `-q acc_debug` starts within seconds but allows 2 h per job and **one submitted job per user**, which every thread
  using this account shares. `-q acc_training` allows 2 days per job and 366 submitted jobs; its queue wait varied.
- `--time` is a hard limit. Checkpoints are written to GPFS as they are saved, so a job stopped at its limit resumes
  with `--resume`. An eval stopped at its limit keeps the episodes synced in the last 5 minutes and resumes with the
  same `--name`.

## Where outputs land

| Job | Output |
|---|---|
| training | `$W/runs/<run>/output/checkpoint-<N>/` (adapter, trainer state, optimizer state), `config.yaml` (the recipe as run), `train-<jobid>.log`, `launches.txt` (one line per job: plan, overrides), `summary.txt` |
| eval | `$W/eval/<name>/` (`results.json`, `episodes-0.jsonl`, `eval-<jobid>.log`, `summary.txt`; `profile-0.json` with `--profile`) |
| Slurm | `$W/logs/<job name>-<jobid>.out` |

Every job ends with one line beginning `SUMMARY` (also appended to `summary.txt`), e.g.:

```
SUMMARY job=49893708 name=dev-base-s0 rc=0 stage_in=11s eval=674s total=685s | eval mistralai/Ministral-3-8B-Instruct-2512-BF16, seed 0, valid True, tasks 140, clean 0.4061, baited 0.1878, turns 3.96, missing 0
SUMMARY job=49893707 run=smoke-ministral-r1 rc=0 stage_in=11s train=78s total=89s | train: 2 logged steps, last loss 0.1266, train_runtime 31.83 s, 15.9 s/step with warm-up and saves, checkpoints [3, 6, 8]
```

Copy an adapter back to the devbox (178 MB in 23 s):

```bash
rsync -a marenostrum-transfer:/gpfs/scratch/nct_382/nct01323/halo-scout/runs/<run>/output/checkpoint-<N>/{adapter_config.json,adapter_model.safetensors,trainer_state.json} <local dir>/
```

## How each job runs

1. Stage-in to the node's local disk (`$TMPDIR`, `/scratch/tmp/<jobid>`): the code bundle, the recipe, the rows,
   the model's whole cache directory (`cp -rL`, 17 to 19 GB in 10 to 14 s; 39 s once on a node with a cold GPFS
   cache), the pack as one tar, the adapter, and a Triton cache left by earlier jobs of the same image.
2. Training only: the image's `/workspace` (62 MB) is copied to the node and Halo's competition-branch code is
   extracted over it (merged, as `infra/hfjobs/entry.py` does), then bound back as `/workspace`; the log line
   `[mn5] halo code in /workspace: competition checkout` confirms it. `/mnt/halo` is bound to the node's copy, so
   recipe paths (`/mnt/halo/data/...`) work unchanged.
3. `singularity exec --nv --cleanenv --home <node dir>`: no host environment, no home on GPFS, only the variables
   the job sets (`SINGULARITYENV_*`): the offline flags, `HF_HOME` on the node, the Modal training image's variables
   (`PYTHONPATH=/workspace`, `CUDA_DEVICE_MAX_CONNECTIONS=1`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`,
   `HALO_DATA_ROOT=/mnt/halo`, `HALO_IN_CONTAINER=1`, `HALO_FLA_L2NORM_FIXED_NB=1`) and caches on the node.
4. Checkpoints go straight to GPFS; eval output is synced to GPFS every 5 minutes and at the end; the Triton cache
   is saved back to `$W/cache/`.

## Measured on 2026-12-08 (MN5 H100, 64 GB)

The H100s of MN5's accelerated partition have 64 GB (63.3 GiB visible), driver 595.

| Job | Measured |
|---|---|
| Eval, Ministral base, 8 dev tasks, seed 0 | 82 s of eval, 99 s of job; model load 13 s |
| Eval, Ministral base, 140 dev tasks, seed 0 | **672 s of eval (11.2 min), 693 s of job**; peak 47.7 GB; prefill 244 s, decode 402 s (27.6 ms per step). The H200 reference took 439 s |
| Training, Ministral 3 8B, `ministral3-8b-lora-c1.yaml`, 200 rows, 6 steps | job 126 s: stage-in 11 s, model load and data prep about 40 s, step 1 17 s, steps 2 to 6 8.0 s each (these rows), final eval and saves 7 s |
| Training, Ministral resume 6 → 8 | job 90 s; resumed from `checkpoint-6` at global step 6, dataloader fast-forwarded, `checkpoint-8` saved |
| Training, Qwen3.5 9B, `final-qwen3.5-9b-lora.yaml`, 200 rows, 3 steps, cold Triton cache | job 259 s: step 1 100 s (fla kernels compiled on the node), steps 2 and 3 20 s and 26 s |
| Training, Qwen resume 3 → 4 (optimizer and RNG state restored), warm Triton cache | job 138 s; the step after load 35 s |

Dev eval of the Ministral base, seed 0, 140 tasks: clean reward 0.4061 and baited 0.1878 here, against 0.3853 and
0.2017 on the H200 at Hugging Face Jobs (`dev-base-s0`, 439 s). The eval is not bit-identical across machines (`scout/DESIGN.md`, "Evaluation"); the
gaps are about one standard error at 140 tasks.

`scout.eval_judge` sizes its batches from the GPU's total memory (`DEVICE_BUDGETS` in `scout/backends.py`); 63.3 GiB is
under the 75 GiB row, so it uses its default of 131,072 padded tokens per batch. That ran without running out of
memory (peak 47.7 GB). Batching changes speed, not samples.

**Seconds per training step for planning.** The smoke rows were a 200-line subset; the full training files were not
copied to MN5 for this setup. On those rows Ministral ran 8.0 s per step after the first; the same recipe on the full
`ministral_c1` file took 12.2 to 12.8 s per step on an H200 at Hugging Face Jobs (`infra/hfjobs/README.md`), and its
rows average 2,272 forwarded tokens per completion against 2,497 for the subset (`check_rows.py`). Plan with 8 to 13 s
per step for Ministral (one epoch of `ministral_c1`, 1,663 steps: 3.7 to 6 h) and 20 to 26 s per step for Qwen (one
epoch of `qwen9b_c1`, 1,518 steps: 8.4 to 11 h), and read the real figure from the progress bar of the first 50 steps
(`tr '\r' '\n' < train-<jobid>.log | grep -E '/[0-9]+ \['`). A dev eval of the base takes 11.6 min of job; tuned
Ministral adapters ran 1.3 to 2 times slower than the base on the H200, so count 15 to 23 min per checkpoint.

**Qwen3.5 and fla.** fla's Triton kernels compile at first use on the compute node without network: the first job
compiled them (Triton cache 1.3 MB → 106 MB, first step 100 s). The jobs save the Triton cache to
`$W/cache/triton-halo-hopper-1.3.0/` and seed later jobs with it, which brought the first step down to 35 s. A warm
cache saves about a minute; it is not needed for correctness. The backward of the GatedDeltaNet runs Halo's torch
implementation on Hopper (`[FLA Backend] common.chunk_bwd_dqkwg -> halo_torch`), as on Modal.

Queue waits seen: `acc_debug` 1 to 5 s (4 jobs); `acc_training` 72 s and 11 min 23 s (2 jobs). Maximum wall time per
job: `acc_debug` 2 h, `acc_training` 2 days (`bsc_queues`).

## Fresh final-answer states (sample.sbatch, states_run.sh)

`scout.train.sample_states` runs one exploration of the policy (the base model, or with `--adapter` a LoRA merged
into it) per (task, seed) pair of a plan, samples `--finals` final answers (4) from the state it reached and grades
them, with `scout.eval_judge`'s batched engine. Each record is a `sample_finals` groups record plus `seed`: the full
conversation (every message, raw reply and tool call with its output), the bait metadata, the finals with their
rewards. `--merge PREFIX` writes one `PREFIX.s<seed>.groups.jsonl` per seed, the input of
`scout.train.supported_answers` (which keys records by task id, so one seed per file).

The plan (`scout.train.states_plan`) and its parts are built on the devbox; each part has its own pack of task trees
(the eval pack's layout, `scout.data.pack_eval` on the part's task lines). Only a part's pack is needed on MN5 while
its shards run, and the driver keeps at most two parts there (the next one uploads while the current one runs).

```bash
# On the devbox: the plan (3,000 pairs, 5 parts of at most ~1.9 GB of archives) and part 1's pack
C=~/.cache/halo-scout
python -m scout.train.states_plan --tasks $C/train_fit.jsonl --exclude $C/v7/excluded_all.txt --eval $C/eval.jsonl \
  --pairs 3000 --part-bytes 1.9e9 --out $C/states/qwen_plan
python -m scout.data.pack_eval --tasks $C/states/qwen_plan.part1.tasks.jsonl --out $C/states/pack-part1 --workers 2

# One part by hand, from MN5's login node (n jobs, i = 0..n-1; rerun the same command to resume):
sbatch -q acc_training --time=00:45:00 -J hs-states-p1-0 --export=ALL,CODE_TAR=$W/code/scout-states-<sha>.tar.gz \
  code/sample.sbatch --plan $W/inputs/states/qwen_plan.part1.jsonl --pack $W/inputs/states/pack-part1 \
  --model Qwen/Qwen3.5-9B --name qwen-states-p1 --shard 0/4 [--adapter DIR] [-- --finals 4 --profile]
# CPU rehearsal: sbatch -q gp_debug --gres=none --export=ALL,CHECK=1,CODE_TAR=... code/sample.sbatch ... (verifies
# every archive of the shard against the manifest, renders the first prompts; no model, no records)

# Everything, from the devbox (waits for the jobs; DRY=1 prints the commands):
systemd-run --user --unit hs-states-run -p MemoryMax=8G nice -n 10 \
  infra/mn5/states_run.sh --prefix $C/states/qwen_plan --name qwen-states --model Qwen/Qwen3.5-9B \
  --code scout-states-<sha>.tar.gz --shards 4 --time 00:45:00
```

- The jobs take their code from `CODE_TAR` (a bundle of their own), never from `code/scout.tar.gz`, which other
  threads' jobs read when they start.
- A shard writes `$W/states/<name>/states-<i>.jsonl` (synced every 5 minutes), `stats-<i>.json`,
  `gpu-<i>-<job>.csv` (nvidia-smi every 30 s), `sample-<job>.log`, and a `SUMMARY` line in `summary.txt`. Pairs
  already written by any shard of the same name are skipped; device failures (CUDA errors, out of memory) are stored
  as `provider` errors and run again; three in one job stop it.
- The driver copies each part's records to `~/.cache/halo-scout/mn5/states/<name>-p<k>/`, deletes the part's pack
  on MN5, and at the end merges into `~/.cache/halo-scout/states/<name>.s<seed>.groups.jsonl`. After a failure it
  stops with the part's pack in place; rerun with `--parts <k>-5` to carry on.

Measured on 2026-12-08 (Qwen3.5-9B base, the first 40 pairs of shard 0/4 of part 1, 64 % large repositories, 4
finals per pair, one group of 40):

| | |
|---|---|
| CPU rehearsal (`gp_debug`, job 49896400) | 99 s: stage-in 69 s, 334 archives verified against the manifest, first prompts 1,092 to 1,328 tokens |
| Smoke (`acc_debug`, job 49896424) | 296 s of job (0.082 GPU-h): stage-in 50 s, model load 10 s, sampling 215 s; 40 of 40 pairs without error |
| Rate | **670 pairs per GPU-hour** of sampling; 23,488 tokens generated (14,088 exploring, 9,400 in 160 finals), 836,291 prompt tokens; GPU utilization 73 % |
| Memory | torch peak 34.7 GB reserved (22.7 GB allocated), nvidia-smi 36.8 GB of 64 GB |
| Records | 3.97 turns and 7.6 operations per exploration; finals reward 0.35, 155 of 160 canonical, none cut; 14 baited pairs. `supported_answers` (v1): 28 ok, 12 nothing supported, no other status |
| Pack part 1 | 334 trees, 1.77 GB, uploaded from the devbox in 470 s (3.8 MB/s) |

The production jobs run groups of 64 pairs, two at a time, so their batches are larger than the smoke's single
group of 40; 670 pairs per GPU-hour is the rate to plan with, not a ceiling. The 3,000 pairs then take at most about
4.5 GPU-hours of sampling plus about 1.5 minutes of stage-in and load per job (20 jobs), about 1.2 hours of wall time
on 4 GPUs once the jobs start.

## How the image and the models got to MN5

- Image: `singularity build --fix-perms halo-hopper-1.3.0.sif docker://public.ecr.aws/whitecircle/halo:hopper-1.3.0`
  on the devbox (singularity-ce 4.1.1; 14.6 GB of layers, about 30 min under `systemd-run -p MemoryMax=8G nice`), then
  `cat` through Oracle into `transfer1` (`ssh -A oracle-vm-nico 'ssh transfer1 "cat > ...part"'`): 11.7 GB in 188 s,
  sha256 compared on both ends. MN5 runs it with `module load singularity/4.1.5`.
- Ministral: `~/src/pretraining/spatial-wow/mn5/sube_hf.py` run on Oracle, which streams each file from Hugging Face
  into `transfer1` and checks LFS sha256 on the fly: 17.87 GB in 717 s.
- Small files go straight from the devbox (`rsync` to `marenostrum-transfer`): 5 to 7 MB/s measured (the dev pack,
  759 MB, in 111 s).
