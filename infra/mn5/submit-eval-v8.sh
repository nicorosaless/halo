#!/bin/bash
# submit-eval-v8.sh NAME MODEL ADAPTER|- small|large|both [sbatch flags...]: eval a model (and an optional adapter
# directory on GPFS) on the dev packs, seed 0, default eval_judge settings, as the v7 pilot's submit-eval.sh did.
# Output in $W/eval/v8-NAME-<pack>-s0, job name hs-ev-v8-NAME-<pack>. Prints the job ids.
set -euo pipefail
W=/gpfs/scratch/nct_382/nct01323/halo-scout; cd $W
NAME=$1; MODEL=$2; A=$3; WHICH=$4; shift 4
AD=()
if [[ $A != - ]]; then
  [[ -f $A/adapter_model.safetensors && -f $A/adapter_config.json ]] || { echo "no adapter in $A" >&2; exit 2; }
  AD=(--adapter "$A")
fi
for p in small large; do
  [[ $WHICH == both || $WHICH == $p ]] || continue
  pack=$W/inputs/devpack.tar; [[ $p == large ]] && pack=$W/inputs/devpack_large.tar
  sbatch --parsable -q ${QOS:-acc_training} --time=${TIME:-01:15:00} -J hs-ev-v8-$NAME-$p "$@" code/eval.sbatch \
    --model "$MODEL" "${AD[@]}" --name v8-$NAME-$p-s0 --pack $pack --seed 0
done
