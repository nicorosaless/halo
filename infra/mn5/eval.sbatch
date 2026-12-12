#!/bin/bash
# `python -m scout.eval_judge` on one H100 of MareNostrum 5, inside Halo's public image (.sif), with no network and no
# credential, as infra/modal/eval_in_image.py runs it. README.md has the commands.
#
#   sbatch [-q acc_debug|acc_training] [--time=HH:MM:SS] [-J name] eval.sbatch \
#       --model HUB_ID --name NAME [--adapter DIR] [--pack devpack.tar|DIR] [--seed 0] [-- EXTRA eval_judge ARGS]
#
# --model    a Hugging Face id present in $HS/hf/hub (the job runs with HF_HUB_OFFLINE=1)
# --adapter  a PEFT adapter directory on GPFS (e.g. $W/adapters/<name> or $W/runs/<run>/output/checkpoint-<N>)
# --pack     an eval pack: a tar whose single top folder holds eval.jsonl, manifest.jsonl and trees/, or a directory;
#            default $W/inputs/devpack.tar (140 dev tasks)
# --name     output folder $W/eval/NAME; if it already holds episodes the eval resumes (finished episodes are kept)
# Everything after `--` goes to scout.eval_judge as is (e.g. `-- --limit 8`).
#SBATCH --job-name=halo-eval
#SBATCH --account=nct_382
#SBATCH --qos=acc_training
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --time=00:30:00
#SBATCH --output=/gpfs/scratch/nct_382/nct01323/halo-scout/logs/%x-%j.out
set -euo pipefail
T0=$(date +%s)

HS=${HS:-/gpfs/projects/nct_382/nct01323/halo-scout}
W=${W:-/gpfs/scratch/nct_382/nct01323/halo-scout}
GPFS_BIND=${GPFS_BIND:-/gpfs}                              # bound into the container (models, runs)
SIF=${SIF:-$(readlink -f "$HS/img/halo-hopper-1.3.0.sif")}
CODE_TAR=${CODE_TAR:-$W/code/scout.tar.gz}

MODEL= NAME= ADAPTER= PACK=$W/inputs/devpack.tar SEED=0 EXTRA=()
while (($#)); do
  case $1 in
    --model) MODEL=$2; shift 2 ;;
    --name) NAME=$2; shift 2 ;;
    --adapter) ADAPTER=$2; shift 2 ;;
    --pack) PACK=$2; shift 2 ;;
    --seed) SEED=$2; shift 2 ;;
    --) shift; EXTRA=("$@"); break ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done
[[ -n $MODEL && -n $NAME ]] || { echo "need --model and --name" >&2; exit 2; }
[[ $NAME =~ ^[A-Za-z0-9._-]+$ ]] || { echo "bad name $NAME" >&2; exit 2; }
MODEL_CACHE=models--${MODEL//\//--}
[[ -d $HS/hf/hub/$MODEL_CACHE ]] || { echo "model $MODEL is not in $HS/hf/hub" >&2; exit 2; }
[[ -z $ADAPTER || -f $ADAPTER/adapter_model.safetensors ]] || { echo "no adapter_model.safetensors in $ADAPTER" >&2; exit 2; }

module load singularity/4.1.5 >/dev/null 2>&1 || true
T=${TMPDIR:-/scratch/tmp/$SLURM_JOB_ID}
mkdir -p "$T"/{code,pack,hf/hub,home,cache/triton,tmp,work,out}
DEST=$W/eval/$NAME
mkdir -p "$DEST"
LOG=$DEST/eval-$SLURM_JOB_ID.log
exec > >(tee -a "$LOG") 2>&1
echo "[mn5] job $SLURM_JOB_ID on $(hostname) $(date -Is), qos ${SLURM_JOB_QOS:-?}, image $SIF"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || echo "[mn5] no GPU on this node"

# --- stage in -----------------------------------------------------------------------------------------------------------
tar -C "$T/code" -xzf "$CODE_TAR"
if [[ -d $PACK ]]; then cp -r "$PACK/." "$T/pack/"; PACK_DIR=$T/pack
else
  tar -C "$T/pack" -xf "$PACK"
  PACK_DIR=$(dirname "$(find "$T/pack" -maxdepth 2 -name eval.jsonl | head -1)")
fi
[[ -f $PACK_DIR/eval.jsonl ]] || { echo "no eval.jsonl in $PACK" >&2; exit 2; }
cp -rL "$HS/hf/hub/$MODEL_CACHE" "$T/hf/hub/"
ADAPTER_ARGS=()
if [[ -n $ADAPTER ]]; then
  mkdir -p "$T/adapter"
  cp "$ADAPTER"/adapter_config.json "$ADAPTER"/adapter_model.safetensors "$T/adapter/"
  ADAPTER_ARGS=(--adapter "$T/adapter")
fi
# Resume: episodes already written by an earlier job of the same name are kept and not redone.
cp -r "$DEST/." "$T/out/" 2>/dev/null || true
rm -f "$T"/out/eval-*.log
TRITON_KEEP=$W/cache/triton-$(basename "$SIF" .sif)
if [[ -d $TRITON_KEEP ]]; then cp -r "$TRITON_KEEP/." "$T/cache/triton/"; fi
T_STAGE=$(date +%s)
echo "[mn5] stage-in $((T_STAGE - T0)) s: $MODEL${ADAPTER:+ + $ADAPTER}, pack $PACK_DIR ($(wc -l < "$PACK_DIR/eval.jsonl") tasks)"

# Copy the output to GPFS every 5 minutes, so a job stopped at its time limit keeps its finished episodes.
sync_out() { rsync -a --exclude 'eval-*.log' "$T/out/" "$DEST/"; }
( while sleep 300; do sync_out || true; done ) &
SYNC_PID=$!

# --- eval: no credential in the environment, no network ---------------------------------------------------------------
export SINGULARITYENV_PYTHONPATH=$T/code
export SINGULARITYENV_HF_HOME=$T/hf
export SINGULARITYENV_HF_HUB_OFFLINE=1 SINGULARITYENV_TRANSFORMERS_OFFLINE=1 SINGULARITYENV_HF_DATASETS_OFFLINE=1
export SINGULARITYENV_HF_HUB_DISABLE_TELEMETRY=1
export SINGULARITYENV_TMPDIR=$T/tmp SINGULARITYENV_XDG_CACHE_HOME=$T/cache
export SINGULARITYENV_TRITON_CACHE_DIR=$T/cache/triton SINGULARITYENV_TORCHINDUCTOR_CACHE_DIR=$T/cache/inductor
export SINGULARITYENV_PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True SINGULARITYENV_PYTHONUNBUFFERED=1
ARGV=(python -m scout.eval_judge --model "$MODEL" "${ADAPTER_ARGS[@]}" --seed "$SEED" --eval-dir "$PACK_DIR"
      --out "$T/out" --workdir "$T/work" "${EXTRA[@]}")
NV=--nv
if [[ ${CHECK:-0} == 1 ]]; then
  # CPU rehearsal (gp_debug): stage-in, then the imports, the model's config and tokenizer offline, the adapter's
  # config and the pack's task count. No generation.
  NV=
  ARGV=(python -c 'import sys, json, torch, transformers, peft, scout.eval_judge as ej
from transformers import AutoConfig, AutoTokenizer
m, pack = sys.argv[1], sys.argv[2]
print("torch", torch.__version__, "transformers", transformers.__version__, "peft", peft.__version__)
print("config", type(AutoConfig.from_pretrained(m)).__name__, "tokenizer", type(AutoTokenizer.from_pretrained(m)).__name__)
if len(sys.argv) > 3: print("adapter", peft.PeftConfig.from_pretrained(sys.argv[3]).peft_type)
print("tasks", sum(1 for _ in open(pack + "/eval.jsonl")))' "$MODEL" "$PACK_DIR" ${ADAPTER:+"$T/adapter"})
fi
echo "[mn5] \$ ${ARGV[*]}"
set +e
singularity exec $NV --cleanenv --home "$T/home" --bind "$T" --bind "$GPFS_BIND" --pwd "$T/code" "$SIF" "${ARGV[@]}"
RC=$?
set -e
T_END=$(date +%s)
kill "$SYNC_PID" 2>/dev/null || true
sync_out
mkdir -p "$TRITON_KEEP" && cp -r "$T/cache/triton/." "$TRITON_KEEP/" 2>/dev/null || true

if [[ -f $DEST/results.json ]]; then
  SUMMARY=$(singularity exec --cleanenv --bind "$T" --bind "$GPFS_BIND" "$SIF" python3 "$T/code/infra/mn5/plan.py" eval-summary "$DEST/results.json" 2>&1 || true)
else
  SUMMARY="no results.json"
fi
LINE="SUMMARY job=$SLURM_JOB_ID name=$NAME rc=$RC stage_in=$((T_STAGE - T0))s eval=$((T_END - T_STAGE))s total=$((T_END - T0))s | $SUMMARY"
echo "$LINE" | tee -a "$DEST/summary.txt"
exit $RC
