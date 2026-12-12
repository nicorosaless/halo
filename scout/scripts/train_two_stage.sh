#!/usr/bin/env bash
# The two-stage scout adapter in one command, from the root of the Halo fork, on one H200:
#
#   bash scout/scripts/train_two_stage.sh qwen3.5-9b <stage-two step>
#   bash scout/scripts/train_two_stage.sh ministral3-8b <stage-two step>
#
# 1. Stage one: the shipped recipe (scout/recipes/<model>-scout-lora.yaml), as for the shipped adapter.
# 2. Merge: the stage-one LoRA folded into the base with Halo's own scripts/after_training/merge_peft_adapters.py
#    (--streaming first, the in-memory merge if it refuses), because Halo's offline GRPO cannot continue a LoRA.
# 3. Stage two: scout/recipes/<model>-scout-stage2-lora.yaml on the merged model (a fresh LoRA, kl_beta 0.05 to the
#    merged model, checkpoints every 50 steps to 300).
# 4. Combine: python -m scout.train.combine_lora folds stage one and stage two at <stage-two step> into one rank-64,
#    alpha-128 LoRA on the original base (--second-on-merged), and checks that its weight delta is the sum of both.
#
# Everything is written under checkpoints/scout-two-stage/<model>/ (ignored by git); the delivered adapter is
# checkpoints/scout-two-stage/<model>/combined. STAGE1_ADAPTER=<local adapter directory> skips stage one and
# uses that adapter (for example a download of the published one). The steps are those of the record of the second stage (merge,
# fresh LoRA, combine); this script itself has not been run end to end.
set -euo pipefail

MODEL_KEY=${1:?usage: train_two_stage.sh qwen3.5-9b|ministral3-8b <stage-two step>}
STEP=${2:?usage: train_two_stage.sh qwen3.5-9b|ministral3-8b <stage-two step>}
case "$MODEL_KEY" in
  qwen3.5-9b) STAGE1_STEP=1518 ;;     # the end of one epoch
  ministral3-8b) STAGE1_STEP=300 ;;   # step 300 of the 800-step schedule
  *) echo "unknown model $MODEL_KEY (qwen3.5-9b or ministral3-8b)" >&2; exit 2 ;;
esac
case "$STEP" in
  ''|*[!0-9]*) echo "the stage-two step is a number, for example 100" >&2; exit 2 ;;
esac

OUT=checkpoints/scout-two-stage/$MODEL_KEY
RECIPE1=scout/recipes/$MODEL_KEY-scout-lora.yaml
RECIPE2=scout/recipes/$MODEL_KEY-scout-stage2-lora.yaml
mkdir -p "$OUT"

if [ -n "${STAGE1_ADAPTER:-}" ]; then
  STAGE1=$STAGE1_ADAPTER
  echo "stage one: using $STAGE1"
else
  echo "stage one: $RECIPE1"
  whitehalo launch grpo/offline "$RECIPE1" -n 1 -- --report_to=none --output_dir="$OUT/stage1"
  STAGE1=$OUT/stage1/checkpoint-$STAGE1_STEP
fi

echo "merge: $STAGE1 into its base"
rm -rf "$OUT/merged"
if ! whitehalo shell -- python scripts/after_training/merge_peft_adapters.py \
    --adapter_dir "$STAGE1" --output_dir "$OUT/merged" --streaming; then
  rm -rf "$OUT/merged"
  whitehalo shell -- python scripts/after_training/merge_peft_adapters.py \
    --adapter_dir "$STAGE1" --output_dir "$OUT/merged"
fi

echo "stage two: $RECIPE2"
whitehalo launch grpo/offline "$RECIPE2" -n 1 -- --report_to=none \
  --model_name_or_path="$OUT/merged" --output_dir="$OUT/stage2"

echo "combine: stage one + stage two at step $STEP"
whitehalo shell -- python -m scout.train.combine_lora --first "$STAGE1" \
  --second "$OUT/stage2/checkpoint-$STEP" --out "$OUT/combined" --second-on-merged --check
echo "two-stage adapter: $OUT/combined"
