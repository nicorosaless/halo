#!/bin/bash
# Halo 1.3.0 offline GRPO (grpo/offline) or SFT (sft) on one H100 of MareNostrum 5, inside Halo's public image converted to a .sif
# (public.ecr.aws/whitecircle/halo:hopper-1.3.0), with Halo's competition-branch code laid over the image's /workspace,
# as infra/modal/train_offline_grpo.py and infra/hfjobs/entry.py do. No network, no token. README.md has the commands.
#
#   sbatch [-q acc_debug|acc_training] [--time=HH:MM:SS] [-J name] train.sbatch \
#       --config NAME.yaml|/abs/path.yaml --rows FILE.jsonl --run RUN [--method grpo/offline|sft] [--save-steps N] \
#       [--overrides "k=v ..."] [--resume]
#
# --method   Halo's method: grpo/offline (default) or sft (scripts/training/sft.py, the v7 SFT arm)
# --config   a file of infra/modal/configs/ in the code bundle, or an absolute path on GPFS
# --rows     the training rows; installed on the node under the path the recipe's `dataset:` names
# --run      run folder $W/runs/RUN: output/ (checkpoints, written on GPFS as they are saved), the effective config,
#            the log of each job and summary.txt
# --resume   resume from the newest complete checkpoint in output/ (a run that holds checkpoints is refused without it)
#SBATCH --job-name=halo-train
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

HS=${HS:-/gpfs/projects/nct_382/nct01323/halo-scout}       # models (hf/hub) and image (img/)
W=${W:-/gpfs/scratch/nct_382/nct01323/halo-scout}           # code, inputs, runs, eval, logs
GPFS_BIND=${GPFS_BIND:-/gpfs}                              # bound into the container (models, runs)
SIF=${SIF:-$(readlink -f "$HS/img/halo-hopper-1.3.0.sif")}
CODE_TAR=${CODE_TAR:-$W/code/scout.tar.gz}                  # this repository (git archive)
HALO_TAR=${HALO_TAR:-$W/code/halo.tar.gz}                   # halo scripts launcher-configs jinja-templates examples

CONFIG= ROWS= RUN= OVERRIDES= RESUME=0 SAVE_STEPS= METHOD=grpo/offline
while (($#)); do
  case $1 in
    --config) CONFIG=$2; shift 2 ;;
    --rows) ROWS=$2; shift 2 ;;
    --run) RUN=$2; shift 2 ;;
    --method) METHOD=$2; shift 2 ;;
    --overrides) OVERRIDES=$2; shift 2 ;;
    --save-steps) SAVE_STEPS=$2; shift 2 ;;
    --resume) RESUME=1; shift ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done
[[ -n $CONFIG && -n $ROWS && -n $RUN ]] || { echo "need --config, --rows and --run" >&2; exit 2; }
[[ $RUN =~ ^[A-Za-z0-9._-]+$ ]] || { echo "bad run name $RUN" >&2; exit 2; }
[[ $METHOD == grpo/offline || $METHOD == sft ]] || { echo "bad method $METHOD (grpo/offline or sft)" >&2; exit 2; }
[[ -n $SAVE_STEPS ]] && OVERRIDES="save_steps=$SAVE_STEPS $OVERRIDES"
[[ -f $ROWS ]] || { echo "no rows file $ROWS" >&2; exit 2; }

module load singularity/4.1.5 >/dev/null 2>&1 || true
T=${TMPDIR:-/scratch/tmp/$SLURM_JOB_ID}       # the node's local disk
mkdir -p "$T"/{code,workspace,mnt-halo/data,mnt-halo/configs,hf/hub,hf/datasets,home,cache,tmp}
RUN_DIR=$W/runs/$RUN
OUT=$RUN_DIR/output
mkdir -p "$RUN_DIR"
LOG=$RUN_DIR/train-$SLURM_JOB_ID.log
exec > >(tee -a "$LOG") 2>&1
echo "[mn5] job $SLURM_JOB_ID on $(hostname) $(date -Is), qos ${SLURM_JOB_QOS:-?}, image $SIF"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || echo "[mn5] no GPU on this node"

# --- stage in: code, config, rows, model, all to the node's disk -----------------------------------------------------
tar -C "$T/code" -xzf "$CODE_TAR"
case $CONFIG in
  /*) cp "$CONFIG" "$T/mnt-halo/configs/" ;;
  *) cp "$T/code/infra/modal/configs/$CONFIG" "$T/mnt-halo/configs/" ;;
esac
CFG=/mnt/halo/configs/$(basename "$CONFIG")
CFG_HOST=$T/mnt-halo/configs/$(basename "$CONFIG")
PLAN() { singularity exec --cleanenv --bind "$T" --bind "$GPFS_BIND" "$SIF" python3 "$T/code/infra/mn5/plan.py" "$@"; }
mapfile -t DATASETS < <(PLAN dataset-paths "$CFG_HOST")
[[ ${#DATASETS[@]} -eq 1 && ${DATASETS[0]} == /mnt/halo/data/* ]] || {
  echo "the recipe must name one dataset under /mnt/halo/data/, got: ${DATASETS[*]}" >&2; exit 2; }
cp "$ROWS" "$T/mnt-halo/data/$(basename "${DATASETS[0]}")"
echo "[mn5] rows $ROWS ($(wc -l < "$ROWS") lines) -> ${DATASETS[0]}"
MODEL=$(sed -n 's/^model_name_or_path:[[:space:]]*\([^[:space:]#]*\).*/\1/p' "$CFG_HOST" | head -1)
MODEL_CACHE=models--${MODEL//\//--}
[[ -d $HS/hf/hub/$MODEL_CACHE ]] || { echo "model $MODEL is not in $HS/hf/hub" >&2; exit 2; }
cp -rL "$HS/hf/hub/$MODEL_CACHE" "$T/hf/hub/"
# Halo's code over the image's /workspace: copy the image's, then the competition checkout's over it (merge).
singularity exec --cleanenv --bind "$T" "$SIF" cp -a /workspace/. "$T/workspace/"
tar -C "$T/workspace" -xzf "$HALO_TAR"
# A warm Triton cache, if an earlier job of the same image left one (Qwen3.5's fla kernels compile at first use).
TRITON_KEEP=$W/cache/triton-$(basename "$SIF" .sif)
mkdir -p "$T/cache/triton"
if [[ -d $TRITON_KEEP ]]; then cp -r "$TRITON_KEEP/." "$T/cache/triton/"; fi
T_STAGE=$(date +%s)
echo "[mn5] stage-in $((T_STAGE - T0)) s: model $MODEL, config $CFG, $(du -sh "$T/hf/hub" | cut -f1) of weights"

# --- plan: fresh, clear or resume ------------------------------------------------------------------------------------
PLAN_OUT=$(PLAN train-plan "$OUT" "$RESUME") || exit 2
echo "[mn5] plan: $PLAN_OUT"
if [[ $PLAN_OUT == clear ]]; then rm -rf "$OUT"; fi
mkdir -p "$OUT"
cp "$CFG_HOST" "$RUN_DIR/config.yaml"
echo "$SLURM_JOB_ID $(date -Is) plan=$PLAN_OUT method=$METHOD config=$CONFIG rows=$ROWS overrides='$OVERRIDES'" >> "$RUN_DIR/launches.txt"
mapfile -d '' -t ARGV < <(PLAN halo-argv "$CFG" "$OUT" "$([[ $PLAN_OUT == resume ]] && echo 1 || echo 0)" "$OVERRIDES" "$METHOD")
((${#ARGV[@]})) || { echo "bad overrides: $OVERRIDES" >&2; exit 2; }
echo "[mn5] \$ ${ARGV[*]}"

# --- train ------------------------------------------------------------------------------------------------------------
export SINGULARITYENV_PYTHONPATH=/workspace
export SINGULARITYENV_CUDA_DEVICE_MAX_CONNECTIONS=1
export SINGULARITYENV_PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export SINGULARITYENV_HF_HOME=$T/hf SINGULARITYENV_HF_DATASETS_CACHE=$T/hf/datasets
export SINGULARITYENV_HF_HUB_OFFLINE=1 SINGULARITYENV_TRANSFORMERS_OFFLINE=1 SINGULARITYENV_HF_DATASETS_OFFLINE=1
export SINGULARITYENV_HF_HUB_DISABLE_TELEMETRY=1
export SINGULARITYENV_TMPDIR=$T/tmp SINGULARITYENV_XDG_CACHE_HOME=$T/cache
export SINGULARITYENV_TRITON_CACHE_DIR=$T/cache/triton SINGULARITYENV_TORCHINDUCTOR_CACHE_DIR=$T/cache/inductor
export SINGULARITYENV_HALO_DATA_ROOT=/mnt/halo SINGULARITYENV_HALO_IN_CONTAINER=1 SINGULARITYENV_HALO_FLA_L2NORM_FIXED_NB=1
export SINGULARITYENV_OMP_NUM_THREADS=8 SINGULARITYENV_PYTHONUNBUFFERED=1
RUN_IN() {
  singularity exec $NV --cleanenv --home "$T/home" --bind "$T" --bind "$GPFS_BIND" \
    --bind "$T/workspace:/workspace" --bind "$T/mnt-halo:/mnt/halo" --pwd /workspace "$SIF" "$@"
}
NV=--nv
if [[ ${CHECK:-0} == 1 ]]; then
  # CPU rehearsal (gp_debug): everything above, then Halo's dry run, Halo's config parser on the recipe and the rows
  # loaded with Halo's dataset loader (pyarrow's JSON reader, which refuses some mixes of column types that json
  # accepts) and rendered with Halo's renderer and the model's tokenizer, offline (SFT: the trained tokens of every
  # row checked against its last assistant message). No training.
  NV=
  if [[ $METHOD == sft ]]; then ROWS_CHECK=check_sft_rows.py; else ROWS_CHECK=check_rows.py; fi
  ARGV=(bash -c 'set -e; python -m halo.cli launch '"$METHOD"' "$1" --dry_run -- "${@:3}";
    python "$2/infra/modal/validate_configs.py" --halo-src /workspace "$1";
    python -c "import sys; from halo.data.sources.loading import load_dataset_from_source as L; print(\"[mn5] halo loads the rows:\", L(sys.argv[1]))" '"${DATASETS[0]}"';
    python "$2/infra/modal/'"$ROWS_CHECK"'" '"${DATASETS[0]}"' --config "$1" --halo-src /workspace' _ "$CFG" "$T/code" "${ARGV[@]:7}")
fi
set +e
RUN_IN bash -c 'echo "[mn5] halo code in /workspace: $([[ -f /workspace/halo/data/pipeline/map_column_types.py ]] && echo competition checkout || echo image release 1.3.0)"; exec "$@"' _ "${ARGV[@]}"
RC=$?
set -e
T_END=$(date +%s)
mkdir -p "$TRITON_KEEP" && cp -r "$T/cache/triton/." "$TRITON_KEEP/" 2>/dev/null || true

SUMMARY=$(PLAN train-summary "$LOG" "$OUT" 2>&1 || true)
LINE="SUMMARY job=$SLURM_JOB_ID run=$RUN rc=$RC stage_in=$((T_STAGE - T0))s train=$((T_END - T_STAGE))s total=$((T_END - T0))s | $SUMMARY"
echo "$LINE" | tee -a "$RUN_DIR/summary.txt"
exit $RC
