#!/bin/bash
# The v9 rollouts on MN5, from the devbox (run it under systemd-run; it waits):
#   1. waits until --at (default 2026-12-10 00:00:30, Europe/Madrid: the daily GPU budget starts at midnight),
#   2. submits one v9_sample.sbatch job per model and shard (acc_training, 1 H100, --time each),
#   3. waits for them, copies every record folder back to $LOCAL, checks the copy, and
#   4. deletes the v9 folder on MN5 (code, plan, pack, records) once the copy matches.
# DRY=1 prints the sbatch commands. Inputs must already be in $HS/v9 (see research/2026-12-09/v9-design.md).
set -euo pipefail
AT=${AT:-2026-12-10 00:00:30}
TIME=${TIME:-01:10:00}
SHARDS=${SHARDS:-2}
CODE=${CODE:-scout-v9-27a1445.tar.gz}
STOP_A=${STOP_A:-2400}
STOP_B=${STOP_B:-720}
MODELS=${MODELS:-qwen ministral}
HS=/gpfs/projects/nct_382/nct01323/halo-scout
W=/gpfs/scratch/nct_382/nct01323/halo-scout
LOCAL=${LOCAL:-$HOME/.cache/halo-scout/mn5/v9}
mkdir -p "$LOCAL"
log() { echo "[v9_night $(date '+%F %T')] $*" | tee -a "$LOCAL/night.log"; }

model_of() { case $1 in qwen) echo Qwen/Qwen3.5-9B ;; ministral) echo mistralai/Ministral-3-8B-Instruct-2512-BF16 ;; esac; }
adapter_of() { case $1 in qwen) echo "$W/adapters/qwen-c1b1518" ;; ministral) echo "$W/adapters/ministral3-8b-current" ;; esac; }

if [[ ! -f $LOCAL/jobs.txt ]]; then
  log "waiting until $AT"
  while (($(date +%s) < $(date -d "$AT" +%s))); do sleep 30; done
  ids=()
  for m in $MODELS; do
    for ((i = 0; i < SHARDS; i++)); do
      cmd="sbatch --parsable -q acc_training --time=$TIME -J hs-v9-$m-$i \
--export=ALL,CODE_TAR=$HS/v9/$CODE,STATES_ROOT=$HS/v9/states $HS/v9/v9_sample.sbatch \
--plan $HS/v9/plan.jsonl --pack $HS/v9/v9-pack.tar --model $(model_of "$m") --name v9-$m \
--adapter $(adapter_of "$m") --shard $i/$SHARDS --stop-a $STOP_A --stop-b $STOP_B"
      if [[ ${DRY:-0} == 1 ]]; then echo "[dry] $cmd"; continue; fi
      id=$(ssh -o ServerAliveInterval=60 marenostrum "$cmd" | tail -1)
      [[ $id =~ ^[0-9]+$ ]] || { log "submit failed for $m $i: $id"; exit 1; }
      ids+=("$id"); log "submitted hs-v9-$m-$i as $id"
    done
  done
  [[ ${DRY:-0} == 1 ]] && exit 0
  echo "${ids[*]}" > "$LOCAL/jobs.txt"
fi
read -r -a ids < "$LOCAL/jobs.txt"
list=$(IFS=,; echo "${ids[*]}")
log "waiting for jobs $list"
while true; do
  out=$(ssh -o ServerAliveInterval=60 marenostrum "squeue -h -j $list -o %i 2>/dev/null; echo END" 2>/dev/null || true)
  [[ $out == *END && -z $(echo "${out%END}" | tr -d '[:space:]') ]] && break
  sleep 120
done
log "jobs done; copying the records"
rsync -a "marenostrum-transfer:$HS/v9/states/" "$LOCAL/states/"
for id in "${ids[@]}"; do rsync -a "marenostrum-transfer:$W/logs/hs-v9-*-$id.out" "$LOCAL/logs/" 2>/dev/null || true; done
remote=$(ssh marenostrum "cd $HS/v9/states && find . -type f -printf '%p %s\n' | sort" | grep -v '^load' || true)
here=$(cd "$LOCAL/states" && find . -type f -printf '%p %s\n' | sort)
if [[ -n $remote && $remote == "$here" ]]; then
  ssh marenostrum "rm -rf $HS/v9" && log "copy matches ($(echo "$here" | wc -l) files); $HS/v9 deleted on MN5"
  touch "$LOCAL/FETCHED"
else
  log "the copy does not match the MN5 folder; nothing deleted"
  exit 1
fi
