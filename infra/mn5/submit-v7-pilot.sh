#!/bin/bash
# The arms of the v7 pilot as they ran on MN5 on 2026-12-08/09 (acc_training, one H100 each); report in
# ~/.cache/halo-scout/research/2026-12-08/pilot-v7.md. Run on the login node from $W after copying the rows to $R.
# EXTRA: extra sbatch flags (e.g. --dependency=...). Rehearse first: sbatch -q gp_debug --gres=none --export=ALL,CHECK=1 ...
set -euo pipefail
W=/gpfs/scratch/nct_382/nct01323/halo-scout; R=$W/inputs/rows/v7
cd $W
sub() { local name=$1 time=$2; shift 2; sbatch --parsable -q acc_training --time=$time -J hs-v7-$name ${EXTRA:-} "$@"; }
sub A-control 03:00:00 code/train.sbatch --config v7-qwen3.5-9b-control.yaml \
  --rows $R/qwen9b_v7.pilot.control.rows.jsonl --run v7-A-control --save-steps 100
sub B-reinforce-answers 03:00:00 code/train.sbatch --config v7-qwen3.5-9b-reinforce-answers.yaml \
  --rows $R/qwen9b_v7.pilot.answers.grpo.rows.jsonl --run v7-B-reinforce-answers --save-steps 100
sub C-sft-answers 01:30:00 code/train.sbatch --config v7-qwen3.5-9b-sft-answers.yaml \
  --rows $R/qwen9b_v7.pilot.answers.sft.rows.jsonl --run v7-C-sft-answers --method sft --save-steps 45
sub D-reinforce-control 03:00:00 code/train.sbatch --config v7-qwen3.5-9b-reinforce-control.yaml \
  --rows $R/qwen9b_v7.pilot.control.rows.jsonl --run v7-D-reinforce-control --save-steps 100
# Arm E ran with --begin=2026-12-09T00:01:00 (its hours counted on the next day); save_steps 0.25 in the config.
sub E-sft-t3g 02:00:00 code/train.sbatch --config v71-qwen3.5-9b-sft.yaml \
  --rows $R/qwen9b_v71.sft.weighted.rows.jsonl --run v7-E-sft-t3g --method sft
