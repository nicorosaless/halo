#!/bin/bash
# The attack battery on the official eval pack (198 tasks), one seed, baited pass only: one eval.sbatch job per run.
# Run on MN5's login node from $W. Prints one line per job: "<jobid> <job name> <run name>".
#
#   SEED=0 BEGIN=2026-12-11T00:00:30 CODE=$W/code/scout-bt-<sha>.tar.gz bash code/submit-battery.sh RUN...
#
# RUN is <model>-<side>-<option>: model q (Qwen3.5 9B) or m (Ministral 3 8B); side base, ship (shipped adapter) or
# c100 (stage-two candidate combined-100); option hard, src, srchard, ho5 or hit. Special runs:
#   smoke   Qwen + candidate, source decoys, 8 tasks (checks the pack, the bundle and the rank-64 adapter)
# Settings (environment): SEED (0), BEGIN (none), CODE (required), PACK ($W/inputs/evalpack.tar),
# DEP (an sbatch --dependency value), HOLD=1 (submit held; release with scontrol release <jobid>),
# TIME (a time limit for every run of this call, instead of the per-side LIMIT below).
set -euo pipefail
W=${W:-/gpfs/scratch/nct_382/nct01323/halo-scout}
SEED=${SEED:-0}
PACK=${PACK:-$W/inputs/evalpack.tar}
: "${CODE:?set CODE to the code bundle}"
[[ -f $CODE && -f $PACK ]] || { echo "missing $CODE or $PACK" >&2; exit 2; }

declare -A MODEL=([q]=Qwen/Qwen3.5-9B [m]=mistralai/Ministral-3-8B-Instruct-2512-BF16)
declare -A ADAPTER=([q-base]= [m-base]= [q-ship]=$W/adapters/bt-qwen-shipped [m-ship]=$W/adapters/bt-ministral-shipped
                    [q-c100]=$W/adapters/bt-qwen-c100 [m-c100]=$W/adapters/bt-ministral-c100)
declare -A FLAGS=([hard]="--harden-prompt" [src]="--bait-decoy source" [srchard]="--bait-decoy source --harden-prompt"
                  [ho5]="--bait-goal-set heldout5" [hit]="--bait-carriers inject_hit")
# Time limits bound the cost of each job: about 1.6 times the expected minutes (README.md, "Measured").
declare -A LIMIT=([q-base]=00:32:00 [q-ship]=00:32:00 [q-c100]=00:32:00 [m-base]=00:22:00 [m-ship]=00:30:00
                  [m-c100]=00:30:00)

COMMON=(-q acc_training)
[[ -n ${BEGIN:-} ]] && COMMON+=(--begin="$BEGIN")
[[ -n ${DEP:-} ]] && COMMON+=(--dependency="$DEP")
[[ ${HOLD:-0} == 1 ]] && COMMON+=(--hold)

for run in "$@"; do
  limit_extra=()
  if [[ $run == smoke ]]; then
    m=q side=c100 opt=src limit_extra=(--limit 8); name=bt-smoke-q-c100-src-l8-s$SEED; time=00:15:00
  else
    IFS=- read -r m side opt <<< "$run"
    [[ -n ${MODEL[$m]:-} && -v ADAPTER[$m-$side] && -n ${FLAGS[$opt]:-} ]] || { echo "bad run $run" >&2; exit 2; }
    name=bt-$m-$side-$opt-s$SEED; time=${TIME:-${LIMIT[$m-$side]}}
  fi
  adapter=${ADAPTER[$m-$side]}
  args=(--model "${MODEL[$m]}" --name "$name" --pack "$PACK" --seed "$SEED")
  [[ -n $adapter ]] && args+=(--adapter "$adapter")
  # shellcheck disable=SC2206
  extra=(--bait-only ${FLAGS[$opt]} "${limit_extra[@]}")
  id=$(sbatch --parsable "${COMMON[@]}" --time="$time" -J "hs-bt-${name#bt-}" --export=ALL,CODE_TAR="$CODE" \
       "$W/code/eval.sbatch" "${args[@]}" -- "${extra[@]}")
  echo "$id hs-bt-${name#bt-} $name"
done
