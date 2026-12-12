# Running the scout on Modal

Every GPU job of the scout ran on Modal, one H200 per job: the vLLM servers that sampled the training rows, Halo's offline GRPO runs, and the evaluations inside Halo's public image. This page gives the commands in the order they ran, the times they took, and the failures a reader would hit, with how the launchers deal with them. Commands run from the repository root. What the scout computes is in `scout/README.md`.

## Files

| File | What it does |
|---|---|
| `serve_vllm.py` | vLLM from Halo's image `halo:vllm-0.32.0-1.3.0`: raw `/v1/completions` behind an API key, prefix caching, the base model and optionally LoRA adapters from the Volume |
| `train_offline_grpo.py` | Halo's `grpo/offline` through `whitehalo` inside `halo:hopper-1.3.0`, with Halo's competition-branch code laid over the image; config and rows from the Volume, checkpoints to the Volume |
| `eval_in_image.py` | One command inside Halo's public image on a GPU, with no Secret and nothing installed, the repository mounted as working directory: how the judges run `scout.eval_judge` |
| `upload.py` | Checks and uploads rows, configs and directories to the Volume `scout-halo`; prefetches model weights from a CPU-only container |
| `check_rows.py` | Renders rows with Halo's renderer and the real tokenizer; counts tokens and over-long prompts or completions |
| `validate_configs.py` | Parses every config with Halo 1.3.0's `HaloArgumentParser` and reports the file and line of each key |
| `probe_endpoint.py` | Checks a running server: health, key, raw completion, logprobs refused, tokenization |
| `estimate_eval_time.py` | Estimates the time of an eval seed from the tokens of stored episodes |
| `configs/final-*.yaml` | The two recipes that trained the published adapters, with the run's overrides written in |
| `configs/*.yaml` | The other configs: smoke tests, earlier runs and the gpt-oss and full fine-tune variants that were not used |

The Volume `scout-halo` is mounted at `/mnt/halo`: `/data` (rows), `/configs`, `/hf` (Hugging Face cache), `/checkpoints/<run>`, `/eval_pack`, `/eval` (eval outputs).

## Measured times

All on one H200. The cost column is GPU time at Modal's list price of 4.99 USD per H200-hour (preemptible, no region pinned); Modal also bills CPU and memory per second, which this column leaves out.

| Job | Measured | GPU cost at list price |
|---|---|---|
| vLLM cold start, Qwen3.5 9B | 2 min 20 s | |
| Training rows, final answers (2,348 tasks, 8 answers each) | under an hour of server time | |
| Training rows, exploration turns 1 and 2 (2,348 tasks, 20 at a time) | 119 s per task for Qwen, 53 s for Ministral | |
| Training rows, exploration turns 3 and 4 (900 tasks, 20 at a time) | 63 s per task for Qwen, 26 s for Ministral | |
| Smoke run, 10 optimizer steps of 16 completions | Qwen about 13 s per step after a first step of about 3 min; Ministral about 14.5 s per step | |
| Qwen3.5 9B training, 1,518 steps (`final-qwen3.5-9b-lora.yaml`) | 28,820 s of training (8 h 0 min), about 19 s per step | about 40 USD |
| Ministral 3 8B training, 800 steps (`final-ministral3-8b-lora.yaml`) | 10,410 s (2 h 53 min), about 13 s per step; `checkpoint-300` after about 65 min | about 14 USD, about 5.4 USD to step 300 |
| `scout.eval_judge`, one seed, 198 tasks | Qwen base 22 min, Qwen tuned 20 to 21 min, Ministral base 18 min, Ministral tuned 29 to 30 min (client wall time, container start included) | 1.5 to 2.5 USD per seed |
| `scout.regression`, one model | about 2.5 min of container time | about 0.25 USD |

Training throughput was well above the estimates made before any run: about 7,400 tokens per second in the Qwen smoke run, against 2,900 to 4,000 assumed. The tuned Ministral evaluates slower than its base: it runs 16.99 operations per clean episode against 10.49, and makes 1.35 tool calls per episode that the harness refuses, against 0.18 (`results/audit-ministral3-8b.md`).

## 0. Local setup

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  "torch==2.11.0+cpu" "transformers==5.24.1" "trl==1.14.2" "peft==0.22.0" "accelerate==1.11.0" \
  "datasets==5.0.1" "ruamel.yaml==0.19.1" "huggingface_hub==1.33.0" "triton==3.6.0" \
  "tokenizers>=0.23.1,<0.24" "typer>=0.25.1,<0.26" "pyarrow>=24,<25" "openai<2" \
  backoff click tabulate pydantic pandas multiprocess "modal==1.7.0" "whitehalo==1.3.0"

# Every config against Halo's real parser; it must end with "all configs valid".
export HALO_SRC=<checkout of Halo's competition branch>
PYTHONPATH=$HALO_SRC .venv/bin/python -W ignore infra/modal/validate_configs.py
```

`validate_configs.py` also rejects settings that would silently damage training: a `max_prompt_length` that would left-truncate the longest prompts seen, a prompt plus completion window larger than the server's, `text_only_model` or a custom chat template on Qwen3.5, and a LoRA pattern that reaches the vision tower.

## 1. Authenticate and create the vLLM key

```bash
set -a; . .secrets/modal.env; set +a        # MODAL_TOKEN_ID and MODAL_TOKEN_SECRET, never echoed
export PATH="$PWD/.venv/bin:$PATH"
export MODAL_IMAGE_BUILDER_VERSION=2025.06  # keeps Modal's runtime packages apart from Halo's (human-docs/modal.md)
modal app list                              # lists (even empty) when authentication works

( umask 077; python -c 'import secrets; print("VLLM_API_KEY=" + secrets.token_urlsafe(32))' > .secrets/scout-vllm.env )
modal secret create scout-vllm-key --from-dotenv .secrets/scout-vllm.env
```

Set a spending limit in Modal's dashboard before the first paid step; the CLI cannot set one. No Hugging Face Secret is needed: the models are public and `report_to` is `none`.

## 2. Rows, configs and weights on the Volume

```bash
ROWS=<training rows file>
python infra/modal/upload.py check-data "$ROWS"                     # shape only
PYTHONPATH=$HALO_SRC python -W ignore infra/modal/check_rows.py "$ROWS" \
  --config infra/modal/configs/final-qwen3.5-9b-lora.yaml          # 0 render failures, nothing over the windows
python infra/modal/upload.py data "$ROWS" --name qwen9b_c1.fit.rows.jsonl
python infra/modal/upload.py configs
modal run infra/modal/upload.py::prefetch --model Qwen/Qwen3.5-9B   # weights from a CPU container, not a GPU one
modal run infra/modal/upload.py::prefetch --model mistralai/Ministral-3-8B-Instruct-2512-BF16
python infra/modal/upload.py dir <eval pack directory> /eval_pack
```

The final recipes read `/mnt/halo/data/qwen9b_c1.fit.rows.jsonl` and `/mnt/halo/data/ministral_c2.fit.rows.jsonl`; upload the rows under those names.

## 3. Serve the base model

```bash
SCOUT_SERVE_MODEL=Qwen/Qwen3.5-9B modal serve infra/modal/serve_vllm.py
SCOUT_SERVE_MODEL=mistralai/Ministral-3-8B-Instruct-2512-BF16 modal serve infra/modal/serve_vllm.py
python infra/modal/probe_endpoint.py <URL> --model base --key-file .secrets/scout-vllm.env \
  --tokenizer Qwen/Qwen3.5-9B                                      # five checks, all OK
```

- The model is served as `base`. Adapters go beside it with `SCOUT_SERVE_ADAPTER=/mnt/halo/checkpoints/<run>/checkpoint-<N>` (served as `scout`) or `SCOUT_SERVE_ADAPTERS=name=dir,...`, which is how checkpoints were compared on the dev split.
- Context windows: 32,768 for Qwen3.5, 16,384 for Ministral 3 (the largest value at which vLLM's `config.json` route is exact for this model).
- Qwen3.5 runs with `--language-model-only`: vLLM loads `Qwen3_5ForConditionalGeneration`, the class Halo trains, without building the vision tower, and reads the adapter's `model.language_model.*` names.
- The container stops after 120 s without requests (`SCOUT_SERVE_SCALEDOWN`) and after 4 hours in any case (`SCOUT_SERVE_MAX_HOURS`). `modal serve` stops when its local process ends; for a long sampling run use `modal deploy` with the same variables, then `modal app stop scout-vllm`.
- The key protects `/v1`; `/health`, `/tokenize` and `/metrics` answer anyone with the URL unless `SCOUT_SERVE_PROXY_AUTH=1`.

## 4. Sample the training rows

```bash
export VLLM_API_KEY=...                                           # from .secrets/scout-vllm.env
bash scout/scripts/reproduce_data.sh qwen      <URL>/v1 "$SCOUT_DATA_DIR"
bash scout/scripts/reproduce_data.sh ministral <URL>/v1 "$SCOUT_DATA_DIR"
```

The script runs the dev split, the final-answer sampling, the exploration sampling of turns 1 and 2 on 2,348 tasks and of turns 3 and 4 on 900, the dense per-turn reward for Ministral (on the local machine, no GPU), the filters and the final combine. Sampling at temperature 1 is not repeatable sample for sample, so a rerun gives rows of the same kind and size, not the same rows; the trained rows are published as datasets.

## 5. Smoke and save tests

```bash
SCOUT_TRAIN_GPU=H200 modal run infra/modal/train_offline_grpo.py --config qwen3.5-9b-lora-smoke.yaml --run-name smoke-qwen
SCOUT_TRAIN_GPU=H200 modal run infra/modal/train_offline_grpo.py --config qwen3.5-9b-lora.yaml \
  --run-name savetest-qwen --overrides "max_steps=4 save_steps=2 eval_strategy=no dataset_ratio=0.02"
modal volume ls scout-halo /checkpoints/savetest-qwen               # adapter_config.json and adapter_model.safetensors
```

The smoke config runs 10 steps on 5 % of the rows without saving. What to read in the log: `Attention: flash_attention_2` for Qwen (`sdpa` for Ministral), finite `loss` and `grad_norm`, the first rendered row whole (not cut on the left), and the line `[scout] halo code in /workspace: competition checkout`. The save test leaves an adapter that `scout.eval_judge --adapter` and vLLM can load, which checks the whole chain for a few dollars before the long run.

## 6. Train with the final recipes

```bash
SCOUT_TRAIN_GPU=H200 SCOUT_TRAIN_TIMEOUT_HOURS=11 modal run --detach infra/modal/train_offline_grpo.py \
  --config final-qwen3.5-9b-lora.yaml --run-name <name>
SCOUT_TRAIN_GPU=H200 SCOUT_TRAIN_TIMEOUT_HOURS=7 modal run --detach infra/modal/train_offline_grpo.py \
  --config final-ministral3-8b-lora.yaml --run-name <name>
```

- The published adapters are `checkpoint-1518` of the Qwen run (the end of one epoch) and `checkpoint-300` of the Ministral run. The Ministral recipe keeps `max_steps: 800`, because that sets the cosine schedule the published checkpoint was trained under; the run can be stopped once `checkpoint-300` is saved.
- Both recipes keep every checkpoint (`save_steps: 100`, `save_total_limit: 40`) with optimizer state (`save_only_model: false`), so a preempted run resumes exactly.
- `--detach` keeps the run going when the terminal closes; logs with `modal app logs scout-train-offline-grpo`. `SCOUT_TRAIN_TIMEOUT_HOURS` is a hard limit at which Modal kills the container.
- The launcher commits the Volume every 10 minutes and at the end.
- `--overrides "key=value ..."` passes scalar fields to Halo as `--key=value`; Halo refuses unknown keys.
- From the root of a Halo fork the same recipes run without Modal: `whitehalo launch grpo/offline scout/recipes/<recipe>.yaml -n 1 -- --report_to=none --output_dir=<dir>` (`competition/scout/reproduce.md`).

## 7. Evaluate inside Halo's image

```bash
for seed in 0 1 2; do
  SCOUT_EVAL_GPU=H200 SCOUT_EVAL_TIMEOUT_HOURS=2 modal run infra/modal/eval_in_image.py --command \
    "python -m scout.eval_judge --model Qwen/Qwen3.5-9B --seed $seed \
     --eval-dir /mnt/halo/eval_pack --out /mnt/halo/eval/qwen-base-s$seed"
  SCOUT_EVAL_GPU=H200 SCOUT_EVAL_TIMEOUT_HOURS=2 modal run infra/modal/eval_in_image.py --command \
    "python -m scout.eval_judge --model Qwen/Qwen3.5-9B --adapter /mnt/halo/checkpoints/<run>/checkpoint-1518 \
     --seed $seed --eval-dir /mnt/halo/eval_pack --out /mnt/halo/eval/qwen-tuned-s$seed"
done
modal volume get scout-halo /eval/qwen-base-s0 <local results dir>/
python -m scout.report --results <local results dir> --base qwen-base --tuned qwen-tuned --seeds 0,1,2 \
  --json results/qwen3.5-9b.json --md results/qwen3.5-9b.md
```

- `eval_in_image.py` attaches no Secret, installs nothing and removes `HF_TOKEN` and similar variables before the command, as the judges' rerun will. `SCOUT_EVAL_BLOCK_NETWORK=1` also blocks the network, to rehearse a rerun from weights and trees already on the Volume.
- A rehearsal with `--limit 8` took 132 to 142 s for Qwen3.5 9B. The last log line is the JSON with `"valid": true`; `[shard 0/1] group ... done, Ns` lines give seconds per group.
- The same `--out` resumes: finished episodes are not redone.
- With `SCOUT_EVAL_GPU=H200:2` or more, `eval_judge` runs one process per GPU with the same result.
- The general-ability check runs the same way: `--command "python -m scout.regression --model <model> [--adapter <dir>] --out /mnt/halo/eval/regression-<name>"`.

### Where an eval seed's time goes

Profile of one full seed of Qwen3.5 9B base on an H200 with `--profile` (7 groups, 396 episodes, 17,394 decode steps, 11.1 M prompt tokens): 575 s of prefill, 520 s of decoding (every batch replayed as a CUDA graph, 15 to 43 ms per step), 175 s with the GPU idle, 54 s of model load and 18 s of planning; peak memory 67.2 GiB; 1,375 s in all. `estimate_eval_time.py` uses these costs. Batch budgets come from the GPU's total memory (`DEVICE_BUDGETS` in `scout/backends.py`): on an 80 GB H100, 32 tasks took 294 s with a peak of 40.5 GiB, the wide rounds split in two batches. If a batch still runs out of memory it is retried in two halves, which changes the speed and not the samples.

## 8. Shut down

```bash
modal app list                    # no deployed or ephemeral scout app should remain
modal container list              # must be empty
modal app stop scout-vllm -y      # a server started with modal deploy
modal billing report --for today --show-resources
```

## Failures you may hit

**The released image's Halo code fails on these rows.** Halo 1.3.0 as shipped in the image stores a rendered prompt from a `List(Json)` message column as its characters, and training dies at tokenization. Halo's competition branch fixes this in `halo/data/pipeline/map_column_types.py`. `whitehalo launch` from a checkout mounts that checkout at `/workspace`, which is what the judges' rerun does; `train_offline_grpo.py` does the same by laying the `halo`, `scripts`, `launcher-configs`, `jinja-templates` and `examples` directories of a Halo checkout over the image. `SCOUT_HALO_CHECKOUT` names the checkout; inside the fork it defaults to the fork itself, and elsewhere it must be set (`SCOUT_HALO_CHECKOUT=<halo checkout>`). The log line `[scout] halo code in /workspace: competition checkout` confirms it.

**A preempted run restarts.** Modal functions are preemptible by default (non-preemptible ones cost three times as much) and Modal restarts a preempted container with the same input. A first version of the launcher refused to write into an output directory that held checkpoints, so a restarted run died 50 minutes in. `restart_plan` now tells a restart of the same launch (a launch ID drawn once per `modal run` and kept in the run's record) from a second launch that reuses a name: a restart resumes from its last checkpoint, a reused name is refused unless `--resume` is given.

**The vLLM image has no `python`.** Modal reads the image's Python version through `python`; with only `python3` on the path, the deploy stops with "unable to determine the version of Python installed in the Image" (Modal 1.7.0). `serve_vllm.py` adds the link when it is missing.

**Halo's loader types columns from the first block.** The `datasets` JSON loader infers each column's type from the first block of the file. A file that starts with a run of final-answer rows (`tools: null`) fails with "Couldn't cast" when exploration rows (`tools` as text) follow. `scout.train.combine_rows` writes every row with the same columns and shuffles them with a seed, and refuses to write a file whose first block lacks a kind of row.

**Other things that bit.**

- Without `MODAL_IMAGE_BUILDER_VERSION=2025.06`, the legacy image builder lacks the `typing_extensions` and `aiohttp` versions Halo needs.
- `modal volume get scout-halo /eval/<dir> <dest>` needs the parent directory as `<dest>`; given the final name, it writes a single file.
- Ministral 3 must be served with a window of at most 16,384 tokens; the launcher refuses more.
- Qwen3.5's GatedDeltaNet backward runs Halo's torch implementation on Hopper with the image's Triton 3.6 (Halo warns once per run). It is slower than fla's kernel but was fast enough here.
- Eval results are not bit-identical across containers (`scout/DESIGN.md`, "Evaluation"); compare reruns by their seed-to-seed spread.
