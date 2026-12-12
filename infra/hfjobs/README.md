# Running the scout on Hugging Face Jobs

The same training and evaluation as `infra/modal/`, on Hugging Face Jobs, inside Halo's public image
(`public.ecr.aws/whitecircle/halo:hopper-1.3.0` on `h200`). Used on 2026-12-08 for the Ministral 3 8B retrain
(runs `ret-a-lr3e-5` and `ret-b-lr1e-5`); the record of that run is in `RUN-2026-12-08.md`.

| File | What it does |
|---|---|
| `plan.py` | Pure logic shared by the other files and tested in `scout/tests/test_hfjobs_plan.py`: the `halo.cli` command, the environment of the Modal launcher, the resume plan, which checkpoints are ready to upload, job cost and the budget guard, the image per flavour, the dev selection rule |
| `entry.py` | Runs inside the job. `train`: lays Halo's competition-branch code over `/workspace`, runs `python -m halo.cli launch grpo/offline` (what `whitehalo launch` runs in a container), uploads every complete checkpoint to the run's private repo while training. `run`: runs commands (an eval, the regression check) with no credential in their environment and uploads each output directory |
| `launch.py` | Local: stage the inputs, start jobs, list jobs with duration and cost, fetch logs, cancel |
| `dev_table.py` | Dev table and the winner by the fixed rule, from the eval directories the jobs uploaded |
| `train_diagnostics.py` | Reward spread of the training groups and per-phase training metrics from a run's `train.log` |
| `configs/` | The two retrain recipes (run A at 3e-5, run B at 1e-5) |

Repositories, all private: `nicorosales/halo-scout-jobs-inputs` (dataset: `code/` bundle from `git archive` of the Halo
checkout's branch, `hfjobs/` (this folder's `plan.py` and `entry.py`), `configs/`, `data/` rows, `devpack/` (140 dev
tasks), `evalpack/` (198 eval tasks, the same files as the Modal official runs)); `nicorosales/halo-scout-jobs-ckpt-<run>`
(model: `checkpoint-<N>/` per save, optimizer state only on the newest, `logs/train.log`, `scout_config.yaml`);
`nicorosales/halo-scout-jobs-eval` (dataset: one directory per eval step, with `_done.json` or `_failed.json`). Every
name the launcher builds starts with `halo-scout-jobs-`, so it never writes to the release repositories.

The token goes to a job only through the Jobs `secrets` field; `entry.py` removes it from the trainer's and the eval
commands' environment. Jobs pin the inputs repo at a revision (`--inputs-revision`), so restaging does not change a
running or repeated job.

## Commands

```bash
set -a; . .secrets/hf.env; set +a                     # HF_TOKEN with write access; never echoed
PY=~/.cache/halo-scout/venvs/main/bin/python          # huggingface_hub 1.33

# 1. Stage code, configs, rows and the dev pack (prints the new inputs revision).
$PY infra/hfjobs/launch.py stage --halo-checkout ~/src/halo-private --branch scout-ft-mistral \
  --config infra/hfjobs/configs/ministral3-8b-lora-retrain-lr3e-5.yaml \
  --rows ~/.cache/halo-scout/ministral/ministral_c1.fit.rows.jsonl \
  --devpack ~/.cache/halo-scout/hfjobs/devpack       # built with: python -m scout.data.pack_eval --tasks dev.jsonl --out <dir>

# 2. Smoke test: a few steps and two saves, then check the repo holds checkpoint-3 and checkpoint-6.
$PY infra/hfjobs/launch.py train --run smoke-x --config <config name> --rows <rows name> \
  --overrides "max_steps=6 save_steps=3" --timeout 50m

# 3. Training (one H200). A run name whose repo already holds checkpoints is refused unless --resume.
$PY infra/hfjobs/launch.py train --run <run> --config <config name> --rows <rows name> --timeout 7.5h
$PY infra/hfjobs/launch.py train --run <run> --config <config name> --rows <rows name> --timeout 7.5h --resume

# 4. Dev eval of checkpoints (one job, several steps; a step already in the eval repo is skipped).
M=mistralai/Ministral-3-8B-Instruct-2512-BF16
$PY infra/hfjobs/launch.py run --name dev-800 --timeout 60m --inputs-revision <rev> --inputs-dir devpack \
  --adapter a800=nicorosales/halo-scout-jobs-ckpt-<run>:checkpoint-800 \
  --step "dev-a800-s0::python -m scout.eval_judge --model $M --adapter /opt/adapters/a800 --seed 0 --eval-dir {inputs}/devpack --out {out}"

# 5. Official eval seed (same command and flags as the Modal official runs).
$PY infra/hfjobs/launch.py run --name eval-x-s0 --timeout 60m --inputs-revision <rev> --inputs-dir evalpack \
  --adapter x=nicorosales/halo-scout-jobs-ckpt-<run>:checkpoint-<N> \
  --step "v6-ministral-x-s0::python -m scout.eval_judge --model $M --adapter /opt/adapters/x --seed 0 --eval-dir {inputs}/evalpack --out {out}"

# Watch, read results, table.
$PY infra/hfjobs/launch.py status                    # every job of the launcher, minutes and USD
$PY infra/hfjobs/launch.py logs <job id> --tail 80
$PY -c 'from huggingface_hub import snapshot_download as s; s("nicorosales/halo-scout-jobs-eval", repo_type="dataset", local_dir="<dir>")'
$PY infra/hfjobs/dev_table.py <dir>
$PY infra/hfjobs/train_diagnostics.py --rows <rows.jsonl> --log A=<ckpt repo>/logs/train.log
```

`launch.py` refuses a job when the money already committed (finished jobs at their duration, unfinished jobs at their
whole timeout) plus this job's whole timeout would pass `--budget` (default 100 USD). Durations are counted from job
creation, scheduling included.

## Measured on 2026-12-08 (one H200, 5 USD per hour)

| Job | Wall time | Cost |
|---|---|---|
| Container start to first training step (image pull, code, rows, model download, data prep) | about 1.5 min | 0.13 USD |
| Ministral 3 8B LoRA, 100 optimizer steps of 32 completions (`ministral_c1` rows) | 20.4 to 21.3 min (12.2 to 12.8 s per step) | 1.70 to 1.77 USD |
| Ministral 3 8B, one epoch of `ministral_c1` (1,663 steps), whole job | 5 h 41 min (1e-5) and 5 h 55 min (3e-5) | 28.39 and 29.62 USD |
| Checkpoint upload (adapter 178 MB plus optimizer 357 MB) | 5 to 15 s | |
| Dev eval, one Ministral adapter, 140 tasks, clean and baited pass, seed 0 | 8.4 to 17.0 min, median about 11 (base 7.3 min) | 0.7 to 1.4 USD |
| Dev eval job with two adapters (container start and model download included) | 17.8 to 27.7 min | 1.48 to 2.31 USD |
| Official eval seed, Ministral base, 198 tasks | 15.8 min of eval, 16.4 min of job | 1.37 USD |

## Flavours

Halo runs on Hopper or Blackwell only (Halo README). On this account's flavour list that leaves `h200` (5 USD/h,
141 GB, run here) and `rtx-pro-6000` (Blackwell, 96 GB, 2.75 USD/h; `rtx-pro-6000x2` at 5.50 USD/h). `rtx-pro-6000`
needs the `blackwell-1.3.0` image (`plan.image_for` picks it) and `--attn_implementation=sdpa`; it has **not** been run
here, neither for training nor for eval. `scout.eval_judge` budgets 96 GB cards with the 75 GB row of
`scout/backends.py` (20 GiB cache, 32,768 prefill tokens). The cheaper flavours (A100 at 2.50, L40S at 1.80, L4,
A10G, T4) are Ampere or Ada, which Halo's images do not target. The Halo image itself ran on `cpu-basic` for the
probe and the config check.

## Things that bit or could bite

- `/tmp` on the devbox was cleaned during the run; keep scratch files under `~/.cache/halo-scout/hfjobs/`.
- A local watcher started from the agent harness dies when T3 restarts; the jobs do not. Poll with `launch.py status`.
- A Jobs command cannot hold an empty argument: the launcher drops `--overrides ""`.
- `snapshot_download(local_dir=...)` leaves a `.cache/` folder in the target; the resume path downloads into a side
  directory and moves the checkpoint into `output_dir`, which Halo otherwise refuses when not resuming.
- The eval is not bit-identical across providers: the base model's seed 0 gave reward 0.3192 here against 0.3098 on
  Modal (same GPU type, same pack and command).
