#!/bin/bash
# submit-eval.sh RUN STEP [small|large|both] [sbatch flags...]: eval a checkpoint of $W/runs/RUN, seed 0, default
# eval_judge settings (the same for every run of the pilot). Prints the job ids.
set -euo pipefail
W=/gpfs/scratch/nct_382/nct01323/halo-scout; cd $W
RUN=$1; STEP=$2; WHICH=${3:-both}; shift 2; (($#)) && shift
A=$W/runs/$RUN/output/checkpoint-$STEP
[[ -f $A/adapter_model.safetensors && -f $A/trainer_state.json ]] || { echo "no complete checkpoint in $A" >&2; exit 2; }
for p in small large; do
  [[ $WHICH == both || $WHICH == $p ]] || continue
  pack=$W/inputs/devpack.tar; [[ $p == large ]] && pack=$W/inputs/devpack_large.tar
  sbatch --parsable -q ${QOS:-acc_training} --time=${TIME:-01:15:00} -J hs-ev-$RUN-$STEP-$p "$@" code/eval.sbatch \
    --model Qwen/Qwen3.5-9B --adapter $A --name $RUN-$STEP-$p-s0 --pack $pack --seed 0
done
