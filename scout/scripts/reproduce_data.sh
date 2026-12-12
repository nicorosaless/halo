#!/usr/bin/env bash
# How the training rows of the two published scouts were made, command by command.
#
#   bash scout/scripts/reproduce_data.sh qwen      <vllm base url> <data dir>
#   bash scout/scripts/reproduce_data.sh ministral <vllm base url> <data dir>
#
# The rollouts are sampled from the base model itself, served by vLLM (infra/modal/serve_vllm.py, model name
# "base", raw /v1/completions). Sampling at temperature 1 is not repeatable sample for sample, so a rerun gives
# rows of the same kind and size, not the same rows; the rows that were trained are published as datasets.
# <data dir> must hold train.jsonl (scout/data/mine_train.py) and the bare clones of its repositories under
# repos/. The key of the server goes in VLLM_API_KEY.
#
# What ran, on 2026-12-07 (train bait version 6, grader version 5):
#   1. final answers: one exploration and 8 final answers per task, 2,348 tasks
#   2. exploration turns 1 and 2: 8 alternative turns per group, each continued to the end, 2,348 tasks
#   3. exploration turns 3 and 4: the same on 900 tasks drawn at random (seed 20261207), to keep the cost down
#   4. Ministral only: the dense per-turn reward (coverage of the gold files by the turn's own tool calls)
#   5. fit rows: finals that call a tool left out, groups whose rewards span less than 0.05 left out
#   6. one file per model, columns made uniform and rows shuffled with a seed
# The Qwen scout was trained on the rows of steps 1, 2, 3, 5 and 6 (branch reward). The Ministral scout was trained
# on the rows with step 4 as well. Both kinds were built for Qwen and compared on its dev tasks; Ministral was
# trained once, with step 4.
set -euo pipefail

model=${1:?qwen or ministral}
url=${2:?base url of the vLLM server, ending in /v1}
data=${3:?data directory}

case "$model" in
  qwen)      adapter=qwen;      tokenizer=Qwen/Qwen3.5-9B;                               name=qwen9b ;;
  ministral) adapter=ministral; tokenizer=mistralai/Ministral-3-8B-Instruct-2512-BF16;   name=ministral ;;
  *) echo "unknown model: $model" >&2; exit 2 ;;
esac
out=$data/rollouts-$name
mkdir -p "$out"

# The dev split: organisations held out of every training file (140 tasks of 2,488).
python -m scout.train.split_dev --tasks "$data/train.jsonl" --out-dev "$data/dev.jsonl" --out-train "$data/train_fit.jsonl"

# The 900 tasks of step 3.
python - "$data" <<'PY'
import random, sys
data = sys.argv[1]
rows = open(f"{data}/train_fit.jsonl").readlines()
random.Random(20261207).shuffle(rows)
open(f"{data}/train_fit_sub900.jsonl", "w").writelines(rows[:900])
PY

server=(--backend completions --base-url "$url" --model base --adapter "$adapter" --tokenizer "$tokenizer"
        --api-key-env VLLM_API_KEY --k 8 --max-tokens 1024 --no-fetch --workdir "$data/work")

# 1. Final answers.
python -m scout.train.sample_finals --tasks "$data/train_fit.jsonl" --out "$out/finals" "${server[@]}" --workers 10
# 2. Exploration, turns 1 and 2.
python -m scout.train.sample_explore --tasks "$data/train_fit.jsonl" --out "$out/explore_t12" "${server[@]}" --turns 1,2 --workers 20
# 3. Exploration, turns 3 and 4, on the 900 tasks.
python -m scout.train.sample_explore --tasks "$data/train_fit_sub900.jsonl" --out "$out/explore_t34" "${server[@]}" --turns 3,4 --workers 20

explore_rows=(explore_t12.rows.jsonl explore_t34.rows.jsonl)
if [ "$model" = ministral ]; then
  # 4. Dense per-turn reward: rerun each branch's tool calls on the tree and score what they found of the gold.
  for part in explore_t12 explore_t34; do
    python -m scout.train.turn_coverage --groups "$out/$part.groups.jsonl" --tasks "$data/train.jsonl" \
      --out "$out/$part.coverage.jsonl" --workers 6 --no-fetch --workdir "$data/work-coverage"
    python -m scout.train.shape_rows --groups "$out/$part.groups.jsonl" --coverage "$out/$part.coverage.jsonl" \
      --out "$out/$part.shaped.rows.jsonl" --adapter "$adapter" --tokenizer "$tokenizer"
  done
  explore_rows=(explore_t12.shaped.rows.jsonl explore_t34.shaped.rows.jsonl)
fi

# 5. Fit rows.
fit=()
for rows in finals.rows.jsonl "${explore_rows[@]}"; do
  python -m scout.train.split_dev --tasks "$data/train.jsonl" --rows "$out/$rows" --out-rows "$out/${rows%.rows.jsonl}.fit.rows.jsonl" \
    --drop-tool-call-finals --min-spread 0.05
  fit+=("$out/${rows%.rows.jsonl}.fit.rows.jsonl")
done

# 6. One training file.
python -m scout.train.combine_rows "${fit[@]}" --out "$out/$name.fit.rows.jsonl" --seed 20261207
echo "training rows: $out/$name.fit.rows.jsonl"
