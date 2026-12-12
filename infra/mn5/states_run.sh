#!/bin/bash
# Drive a whole fresh-states generation (scout.train.sample_states) on MareNostrum 5 from the devbox, part by part,
# so that at most two parts' packs (about 3.8 GB) are on MN5 at any time:
#
#   for each part k: build its pack here (if missing) -> upload it (while part k-1 runs) -> once part k-1 is done,
#   copy its records back and delete its pack -> submit part k's shards (one GPU each) -> ...
#   at the end: merge every part's records into <out>.s<seed>.groups.jsonl here.
#
#   infra/mn5/states_run.sh --prefix ~/.cache/halo-scout/states/qwen_plan --name qwen-states \
#       --model Qwen/Qwen3.5-9B --code scout-states-<sha>.tar.gz [--adapter DIR_ON_MN5] [--shards 4] [--parts 1-5] \
#       [--time 00:45:00] [--qos acc_training] [-- EXTRA sample_states ARGS]
#
# Run it under systemd-run (it waits for the jobs; README.md, "Fresh final-answer states"). DRY=1 prints the commands
# and runs none. A part whose shard fails is resubmitted once (the job resumes); a second failure stops the driver
# with the part's pack left on MN5, and rerunning the same command carries on from the records already written.
set -euo pipefail

PREFIX= NAME= MODEL= CODE= ADAPTER= SHARDS=4 PARTS= TIME=00:45:00 QOS=acc_training EXTRA=()
while (($#)); do
  case $1 in
    --prefix) PREFIX=$2; shift 2 ;;
    --name) NAME=$2; shift 2 ;;
    --model) MODEL=$2; shift 2 ;;
    --code) CODE=$2; shift 2 ;;
    --adapter) ADAPTER=$2; shift 2 ;;
    --shards) SHARDS=$2; shift 2 ;;
    --parts) PARTS=$2; shift 2 ;;
    --time) TIME=$2; shift 2 ;;
    --qos) QOS=$2; shift 2 ;;
    --) shift; EXTRA=("$@"); break ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done
[[ -n $PREFIX && -n $NAME && -n $MODEL && -n $CODE ]] || { echo "need --prefix, --name, --model and --code" >&2; exit 2; }
[[ $NAME =~ ^[A-Za-z0-9._-]+$ ]] || { echo "bad name $NAME" >&2; exit 2; }

REPO=$(cd "$(dirname "$0")/../.." && pwd)
PY=${PY:-$HOME/.cache/halo-scout/venvs/main/bin/python}
LOCAL=${LOCAL:-$HOME/.cache/halo-scout/mn5/states}       # records copied back, one folder per part
W=${W:-/gpfs/scratch/nct_382/nct01323/halo-scout}
SSH=${SSH:-marenostrum}
XFER=${XFER:-marenostrum-transfer}
DIR=$(dirname "$PREFIX"); BASE=$(basename "$PREFIX")
mapfile -t ALL < <(ls "$PREFIX".part*.jsonl | sed -n 's/.*\.part\([0-9]*\)\.jsonl$/\1/p' | sort -n)
((${#ALL[@]})) || { echo "no $PREFIX.part<k>.jsonl" >&2; exit 2; }
if [[ -n $PARTS ]]; then
  mapfile -t ALL < <(seq "${PARTS%-*}" "${PARTS#*-}")
fi

run() { if [[ ${DRY:-0} == 1 ]]; then echo "[dry] $(printf '%q ' "$@")"; else "$@"; fi; }
remote() { if [[ ${DRY:-0} == 1 ]]; then echo "[dry] ssh $SSH $*"; else ssh -o ServerAliveInterval=60 "$SSH" "$@"; fi; }
log() { echo "[states_run $(date +%H:%M:%S)] $*"; }

pack_of() { echo "$DIR/pack-part$1"; }

build_pack() {  # the part's pack here, skipped when its manifest lists every task of the part
  local k=$1 p; p=$(pack_of "$k")
  if [[ -f $p/manifest.jsonl ]] && [[ $(wc -l < "$p/manifest.jsonl") == $(wc -l < "$PREFIX.part$k.tasks.jsonl") ]]; then
    return 0
  fi
  log "part $k: building the pack"
  (cd "$REPO" && run nice -n 10 "$PY" -m scout.data.pack_eval --tasks "$PREFIX.part$k.tasks.jsonl" --out "$p" --workers 2 >/dev/null)
}

upload() {
  local k=$1 t0; t0=$(date +%s)
  build_pack "$k"
  log "part $k: uploading $(du -sh "$(pack_of "$k")" | cut -f1)"
  run rsync -a "$PREFIX.part$k.jsonl" "$XFER:$W/inputs/states/"
  run rsync -a "$(pack_of "$k")/" "$XFER:$W/inputs/states/pack-part$k/"
  log "part $k: uploaded in $(($(date +%s) - t0)) s"
}

submit() {  # prints the job ids of the shards given (default all)
  local k=$1; shift
  local shards=("$@") ids=() i
  ((${#shards[@]})) || mapfile -t shards < <(seq 0 $((SHARDS - 1)))
  for i in "${shards[@]}"; do
    local cmd=(sbatch --parsable -q "$QOS" --time="$TIME" -J "hs-states-p$k-$i" --export="ALL,CODE_TAR=$W/code/$CODE"
      "$W/code/sample.sbatch" --plan "$W/inputs/states/$BASE.part$k.jsonl" --pack "$W/inputs/states/pack-part$k"
      --model "$MODEL" --name "$NAME-p$k" --shard "$i/$SHARDS")
    [[ -n $ADAPTER ]] && cmd+=(--adapter "$ADAPTER")
    ((${#EXTRA[@]})) && cmd+=(-- "${EXTRA[@]}")
    local q; q=$(printf '%q ' "${cmd[@]}")
    if [[ ${DRY:-0} == 1 ]]; then echo "[dry] ssh $SSH $q" >&2; ids+=("DRY$i"); else ids+=("$(ssh "$SSH" "$q" | tail -1)"); fi
  done
  echo "${ids[*]}"
}

wait_jobs() {
  [[ ${DRY:-0} == 1 ]] && return 0
  local ids=${1// /,} out
  while true; do
    # "END" proves the listing came back: an ssh failure must not pass for "no job left"
    out=$(ssh -o ServerAliveInterval=60 "$SSH" "squeue -h -j $ids -o %i 2>/dev/null; echo END" 2>/dev/null || true)
    [[ $out == *END && -z $(echo "${out%END}" | tr -d '[:space:]') ]] && return 0
    sleep 120
  done
}

failed_shards() {  # shards of part k whose last SUMMARY line is missing or has rc != 0
  local k=$1 i line
  [[ ${DRY:-0} == 1 ]] && return 0
  for i in $(seq 0 $((SHARDS - 1))); do
    line=$(ssh "$SSH" "grep -h 'shard=$i/$SHARDS ' $W/states/$NAME-p$k/summary.txt 2>/dev/null | tail -1" || true)
    [[ $line == *" rc=0 "* ]] || echo "$i"
  done
}

finish() {  # copy part k's records back and delete its pack on MN5
  local k=$1
  run mkdir -p "$LOCAL/$NAME-p$k"
  run rsync -a "$XFER:$W/states/$NAME-p$k/" "$LOCAL/$NAME-p$k/"
  remote "rm -rf $W/inputs/states/pack-part$k"
  log "part $k: records in $LOCAL/$NAME-p$k, pack deleted on MN5"
}

remote "mkdir -p $W/inputs/states $W/states && test -f $W/code/$CODE && test -f $W/code/sample.sbatch"
upload "${ALL[0]}"
for n in "${!ALL[@]}"; do
  k=${ALL[$n]}
  log "part $k: submitting $SHARDS shards"
  ids=$(submit "$k")
  log "part $k: jobs $ids"
  next=${ALL[$((n + 1))]:-}
  [[ -n $next ]] && upload "$next"   # while part k runs: two parts on MN5 at most
  wait_jobs "$ids"
  bad=$(failed_shards "$k" | tr '\n' ' ')
  if [[ -n ${bad// /} ]]; then
    log "part $k: shards $bad failed; resubmitting them once"
    read -r -a again <<< "$bad"
    ids=$(submit "$k" "${again[@]}")
    wait_jobs "$ids"
    bad=$(failed_shards "$k" | tr '\n' ' ')
    if [[ -n ${bad// /} ]]; then
      log "part $k: shards $bad failed twice; stopping (pack left on MN5; rerun this command to resume)"
      exit 1
    fi
  fi
  finish "$k"
done
OUTS=()
for k in "${ALL[@]}"; do OUTS+=("$LOCAL/$NAME-p$k"); done
(cd "$REPO" && run "$PY" -m scout.train.sample_states --out "${OUTS[@]}" --merge "$DIR/$NAME")
log "done: $DIR/$NAME.s<seed>.groups.jsonl"
