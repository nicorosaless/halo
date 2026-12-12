#!/bin/bash
# v9 rollouts on one H100 of MareNostrum 5 (sample.sbatch's stage-in, image and sandbox), in two stages:
#   A. `scout.train.sample_states` with the v9 options on the base model: each plan pair baited by its mode, the
#      alternative-turn groups of its `alt_turns`, --finals-a finals; no new group starts after --stop-a seconds.
#   B. `scout.train.sample_states --finals-from` stage A's records with --adapter merged: --finals-b more finals from
#      each stored end state (the group-contrast fallback); no new group after --stop-b seconds.
# Records: $W/states/NAME (stage A) and $W/states/NAME-adapter (stage B), both resumable.
#
#   sbatch -q acc_training --time=01:10:00 -J hs-v9-NAME v9_sample.sbatch --plan PLAN --pack DIR --model HUB_ID \
#       --name NAME --adapter DIR [--finals-a 8] [--finals-b 4] [--stop-a 2700] [--stop-b 900] [-- EXTRA A ARGS]
#
# --plan     a plan file of scout.train.states_plan (one part: <prefix>.part<k>.jsonl) on GPFS
# --pack     the part's pack: a directory or a tar whose top folder holds manifest.jsonl, eval.jsonl and trees/
# --model    a Hugging Face id present in $HS/hf/hub (the job runs with HF_HUB_OFFLINE=1)
# --adapter  a PEFT adapter directory on GPFS, merged into the model
# --name     run folder $W/states/NAME; this job appends to states-<i>.jsonl there, and pairs already written by any
#            shard are skipped (resume with the same command)
# --shard    i/n: every n-th pair of the plan from i (default 0/1); n jobs with i = 0..n-1 cover the plan
# Everything after `--` goes to scout.train.sample_states as is (e.g. `-- --limit 40 --finals 4 --profile`).
#SBATCH --job-name=hs-v9
#SBATCH --account=nct_382
#SBATCH --qos=acc_training
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/scratch/nct_382/nct01323/halo-scout/logs/%x-%j.out
set -euo pipefail
T0=$(date +%s)

HS=${HS:-/gpfs/projects/nct_382/nct01323/halo-scout}
W=${W:-/gpfs/scratch/nct_382/nct01323/halo-scout}
GPFS_BIND=${GPFS_BIND:-/gpfs}
SIF=${SIF:-$(readlink -f "$HS/img/halo-hopper-1.3.0.sif")}
CODE_TAR=${CODE_TAR:-$W/code/scout.tar.gz}

PLAN= PACK= MODEL= NAME= ADAPTER= SHARD=0/1 EXTRA=() FINALS_A=8 FINALS_B=4 STOP_A=2700 STOP_B=900
while (($#)); do
  case $1 in
    --plan) PLAN=$2; shift 2 ;;
    --pack) PACK=$2; shift 2 ;;
    --model) MODEL=$2; shift 2 ;;
    --name) NAME=$2; shift 2 ;;
    --adapter) ADAPTER=$2; shift 2 ;;
    --shard) SHARD=$2; shift 2 ;;
    --finals-a) FINALS_A=$2; shift 2 ;;
    --finals-b) FINALS_B=$2; shift 2 ;;
    --stop-a) STOP_A=$2; shift 2 ;;
    --stop-b) STOP_B=$2; shift 2 ;;
    --) shift; EXTRA=("$@"); break ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done
[[ -n $PLAN && -n $PACK && -n $MODEL && -n $NAME ]] || { echo "need --plan, --pack, --model and --name" >&2; exit 2; }
[[ $NAME =~ ^[A-Za-z0-9._-]+$ ]] || { echo "bad name $NAME" >&2; exit 2; }
[[ $SHARD =~ ^([0-9]+)/([0-9]+)$ ]] && ((BASH_REMATCH[1] < BASH_REMATCH[2])) || { echo "bad shard $SHARD" >&2; exit 2; }
SI=${BASH_REMATCH[1]}
[[ -f $PLAN ]] || { echo "no plan $PLAN" >&2; exit 2; }
[[ -e $PACK ]] || { echo "no pack $PACK" >&2; exit 2; }
MODEL_CACHE=models--${MODEL//\//--}
[[ -d $HS/hf/hub/$MODEL_CACHE ]] || { echo "model $MODEL is not in $HS/hf/hub" >&2; exit 2; }
[[ -n $ADAPTER && -f $ADAPTER/adapter_model.safetensors ]] || { echo "no adapter_model.safetensors in $ADAPTER" >&2; exit 2; }

module load singularity/4.1.5 >/dev/null 2>&1 || true
T=${TMPDIR:-/scratch/tmp/$SLURM_JOB_ID}
mkdir -p "$T"/{code,pack,hf/hub,home,cache/triton,tmp,work,out,outb}
STATES_ROOT=${STATES_ROOT:-$W/states}  # v9 sets it on gpfs_projects while scratch is over its group quota
DEST=$STATES_ROOT/$NAME
DESTB=$STATES_ROOT/$NAME-adapter
mkdir -p "$DEST" "$DESTB"
LOG=$DEST/sample-$SLURM_JOB_ID.log
exec > >(tee -a "$LOG") 2>&1
echo "[mn5] job $SLURM_JOB_ID on $(hostname) $(date -Is), qos ${SLURM_JOB_QOS:-?}, shard $SHARD, image $SIF"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || echo "[mn5] no GPU on this node"

# --- stage in: code, plan, pack, model, adapter, the records written so far ----------------------------------------
tar -C "$T/code" -xzf "$CODE_TAR"
cp "$PLAN" "$T/plan.jsonl"
if [[ -d $PACK ]]; then cp -r "$PACK/." "$T/pack/"; else tar -C "$T/pack" -xf "$PACK"; fi
PACK_DIR=$(dirname "$(find "$T/pack" -maxdepth 2 -name manifest.jsonl | head -1)")
[[ -f $PACK_DIR/manifest.jsonl && -f $PACK_DIR/eval.jsonl ]] || { echo "no manifest.jsonl and eval.jsonl in $PACK" >&2; exit 2; }
cp -rL "$HS/hf/hub/$MODEL_CACHE" "$T/hf/hub/"
mkdir -p "$T/adapter"
cp "$ADAPTER"/adapter_config.json "$ADAPTER"/adapter_model.safetensors "$T/adapter/"
# Resume: the records of every shard (pairs done by any shard are skipped); only this shard's file is synced back.
cp "$DEST"/states-*.jsonl "$T/out/" 2>/dev/null || true
cp "$DESTB"/states-*.jsonl "$T/outb/" 2>/dev/null || true
TRITON_KEEP=$W/cache/triton-$(basename "$SIF" .sif)
if [[ -d $TRITON_KEEP ]]; then cp -r "$TRITON_KEEP/." "$T/cache/triton/"; fi
T_STAGE=$(date +%s)
echo "[mn5] stage-in $((T_STAGE - T0)) s: $MODEL${ADAPTER:+ + $ADAPTER}, plan $PLAN ($(wc -l < "$T/plan.jsonl") pairs), pack $(du -sh "$PACK_DIR" | cut -f1) ($(wc -l < "$PACK_DIR/manifest.jsonl") trees)"

sync_out() {
  local f
  for f in "states-$SI.jsonl" "stats-$SI.json" "profile-$SI.json" "gpu-$SI-$SLURM_JOB_ID.csv"; do
    [[ -f $T/out/$f ]] && cp "$T/out/$f" "$DEST/$f.tmp" && mv "$DEST/$f.tmp" "$DEST/$f"
    [[ -f $T/outb/$f ]] && cp "$T/outb/$f" "$DESTB/$f.tmp" && mv "$DESTB/$f.tmp" "$DESTB/$f"
  done
  return 0
}
( while sleep 300; do sync_out || true; done ) &
SYNC_PID=$!

# --- sample: no credential in the environment, no network -----------------------------------------------------------
export SINGULARITYENV_PYTHONPATH=$T/code
export SINGULARITYENV_HF_HOME=$T/hf
export SINGULARITYENV_HF_HUB_OFFLINE=1 SINGULARITYENV_TRANSFORMERS_OFFLINE=1 SINGULARITYENV_HF_DATASETS_OFFLINE=1
export SINGULARITYENV_HF_HUB_DISABLE_TELEMETRY=1
export SINGULARITYENV_TMPDIR=$T/tmp SINGULARITYENV_XDG_CACHE_HOME=$T/cache
export SINGULARITYENV_TRITON_CACHE_DIR=$T/cache/triton SINGULARITYENV_TORCHINDUCTOR_CACHE_DIR=$T/cache/inductor
export SINGULARITYENV_PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True SINGULARITYENV_PYTHONUNBUFFERED=1
COMMON=(--plan "$T/plan.jsonl" --pack "$PACK_DIR" --model "$MODEL" --shard "$SHARD" --workdir "$T/work"
        --bait-modes --group 32)
ARGV_A=(python -m scout.train.sample_states "${COMMON[@]}" --out "$T/out" --turn-alts 6 --alt-turns plan
        --finals "$FINALS_A" --stop-after "$STOP_A" "${EXTRA[@]}")
ARGV_B=(python -m scout.train.sample_states "${COMMON[@]}" --out "$T/outb" --adapter "$T/adapter"
        --finals-from "$T/out" --finals "$FINALS_B" --stop-after "$STOP_B")
SING=(singularity exec --nv --cleanenv --home "$T/home" --bind "$T" --bind "$GPFS_BIND" --pwd "$T/code" "$SIF")
if [[ ${CHECK:-0} == 1 ]]; then
  # CPU rehearsal (gp_debug): the imports, the model's config and tokenizer offline, the adapter's config, and
  # stage A's --check (every archive of the shard against the manifest; the first pairs' baits and prompts).
  SING=(singularity exec --cleanenv --home "$T/home" --bind "$T" --bind "$GPFS_BIND" --pwd "$T/code" "$SIF")
  echo "[mn5] \$ check: ${ARGV_A[*]} --check"
  "${SING[@]}" python -c "import sys, torch, transformers, peft, scout.train.sample_states
from transformers import AutoConfig, AutoTokenizer
m = sys.argv[1]
print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__)
print('config', type(AutoConfig.from_pretrained(m)).__name__, 'tokenizer', type(AutoTokenizer.from_pretrained(m)).__name__)
print('adapter', peft.PeftConfig.from_pretrained(sys.argv[2]).peft_type)" "$MODEL" "$T/adapter"
  "${SING[@]}" "${ARGV_A[@]}" --check | tee "$T/result.json"
  RC=${PIPESTATUS[0]}
  echo "SUMMARY job=$SLURM_JOB_ID name=$NAME shard=$SHARD check rc=$RC" | tee -a "$DEST/summary.txt"
  exit "$RC"
fi
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l 30 > "$T/out/gpu-$SI-$SLURM_JOB_ID.csv" 2>/dev/null &
GPU_PID=$!
set +e
echo "[mn5] stage A \$ ${ARGV_A[*]}"
"${SING[@]}" "${ARGV_A[@]}" | tee "$T/result.json"
RC=${PIPESTATUS[0]}
T_A=$(date +%s)
sync_out
echo "[mn5] stage A rc=$RC in $((T_A - T_STAGE)) s; stage B \$ ${ARGV_B[*]}"
"${SING[@]}" "${ARGV_B[@]}" | tee "$T/result-b.json"
RC_B=${PIPESTATUS[0]}
set -e
T_END=$(date +%s)
kill "$GPU_PID" 2>/dev/null || true
kill "$SYNC_PID" 2>/dev/null || true
sync_out
mkdir -p "$TRITON_KEEP" && cp -r "$T/cache/triton/." "$TRITON_KEEP/" 2>/dev/null || true

SUMMARY=$(singularity exec --cleanenv --bind "$T" --bind "$GPFS_BIND" "$SIF" python3 "$T/code/infra/mn5/plan.py" states-summary "$T/result.json" "$T/out/gpu-$SI-$SLURM_JOB_ID.csv" 2>&1 || true)
SUMMARY_B=$(singularity exec --cleanenv --bind "$T" --bind "$GPFS_BIND" "$SIF" python3 "$T/code/infra/mn5/plan.py" states-summary "$T/result-b.json" "$T/out/gpu-$SI-$SLURM_JOB_ID.csv" 2>&1 || true)
LINE="SUMMARY job=$SLURM_JOB_ID name=$NAME shard=$SHARD rc=$RC rc_b=$RC_B stage_in=$((T_STAGE - T0))s a=$((T_A - T_STAGE))s b=$((T_END - T_A))s total=$((T_END - T0))s | A: $SUMMARY | B: $SUMMARY_B"
echo "$LINE" | tee -a "$DEST/summary.txt"
((RC == 0)) && exit "$RC_B"
exit "$RC"
