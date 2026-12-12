#!/usr/bin/env bash
# Build the v7.1 training data for one model, CPU only (no model call, no paid service). Reads v7's outputs and never
# writes under ~/.cache/halo-scout/v7.
#
#   scout/scripts/v71_build.sh qwen|ministral [all|supported|rows|audit|checks|manifest]
#
# Long (supported: about 10 minutes): run it under systemd-run with a memory cap, for example
#   systemd-run --user --unit v71-qwen -p MemoryMax=8G nice -n 10 bash -c \
#       'scout/scripts/v71_build.sh qwen all > ~/.cache/halo-scout/v7.1/logs/build-qwen.log 2>&1'
# supported resumes where it stopped; delete its output to rebuild it from nothing.
set -euo pipefail
MODEL=${1:?qwen or ministral}
STEP=${2:-all}
REPO=$(cd "$(dirname "$0")/.." && pwd)
C=${HALO_SCOUT_CACHE:-$HOME/.cache/halo-scout}
V7=${V7:-$C/v7}
V=${V71:-$C/v7.1}
P=${PYTHON:-$C/venvs/main/bin/python}
HALO=${HALO_SRC:-$HOME/src/halo-private}
cd "$REPO"
export PYTHONPATH=$REPO
mkdir -p "$V/logs" "$V/work" "$V/pilot"
case "$MODEL" in
  qwen) D=$C/round2; PFX=qwen9b; X1=qwen9b_x1; X2=qwen9b_x2_t34; F=qwen9b_f2; CFG=qwen3.5-9b ;;
  ministral) D=$C/ministral; PFX=ministral; X1=ministral_x1; X2=ministral_x2_t34; F=ministral_f1; CFG=ministral3-8b ;;
  *) echo "model: qwen or ministral" >&2; exit 2 ;;
esac
want() { [ "$STEP" = all ] || [ "$STEP" = "$1" ]; }
timed() { local t0=$SECONDS; echo "== $1 $(date -Is)" >&2; shift; "$@"; echo "== took $((SECONDS - t0)) s" >&2; }

if want supported; then
  timed "supported t3g $F" "$P" -m scout.train.supported_answers --mode t3g --groups "$D/$F.groups.jsonl" \
      --tasks "$C/train.jsonl" --exclude "$V7/excluded_all.txt" --adapter "$MODEL" --out "$V/$F.supported.t3g.jsonl" \
      --workdir "$V/work" --workers 4
fi
if want rows; then
  timed rows "$P" -m scout.train.v71_rows --prefix "$PFX" --adapter "$MODEL" --finals "$D/$F.groups.jsonl" \
      --supported "$V/$F.supported.t3g.jsonl" --control "$V7/${PFX}_v7.control.rows.jsonl" --tasks "$C/train.jsonl" \
      --exclude "$V7/excluded_all.txt" --pilot-ids "$V7/pilot/${PFX}_pilot_task_ids.txt" --eval "$C/eval.jsonl" \
      --out-dir "$V"
fi
if want audit; then
  timed audit "$P" -m scout.train.v7_audit --no-merged \
      --rows "$V/${PFX}_v71.grpo.rows.jsonl" "$V/${PFX}_v71.finals.grpo.rows.jsonl" "$V/${PFX}_v71.sft.rows.jsonl" \
      --groups "$D/$X1.groups.jsonl" "$D/$X2.groups.jsonl" "$D/$F.groups.jsonl" --tasks "$C/train.jsonl" \
      --exclude "$V7/excluded_all.txt" --dev "$C/dev.jsonl" --eval "$C/eval.jsonl" --dev-large "$V7/dev_large.jsonl" \
      --out "$V/${PFX}_v71.audit.json"
fi
if want checks; then
  # Halo's own rendering on CPU: render failures and lengths (GRPO), trained span (SFT). Halo needs triton and boto3
  # at import; the shared venv has neither, so VALIDATE_PATH may add unpacked wheels (not installed).
  HP=$HALO:${VALIDATE_PATH:-$(cat "$V7/scripts/validate_pythonpath.txt" 2>/dev/null || true)}
  for R in grpo finals.grpo; do
    timed "check_rows $R" env PYTHONPATH="$HP" "$P" infra/modal/check_rows.py "$V/${PFX}_v71.$R.rows.jsonl" \
        --config "infra/modal/configs/v71-$CFG-grpo.yaml" --halo-src "$HALO" \
        > "$V/logs/${PFX}_v71.$R.check_rows.json" 2>"$V/logs/${PFX}_v71.$R.check_rows.err" || { cat "$V/logs/${PFX}_v71.$R.check_rows.json"; exit 1; }
  done
  timed "check_sft_rows" env PYTHONPATH="$HP" "$P" infra/modal/check_sft_rows.py "$V/${PFX}_v71.sft.rows.jsonl" \
      --config "infra/modal/configs/v71-$CFG-sft.yaml" --halo-src "$HALO" \
      > "$V/logs/${PFX}_v71.sft.check_sft.json" 2>"$V/logs/${PFX}_v71.sft.check_sft.err" || { cat "$V/logs/${PFX}_v71.sft.check_sft.json"; exit 1; }
  timed validate_configs env PYTHONPATH="$HP" "$P" infra/modal/validate_configs.py --halo-src "$HALO" \
      infra/modal/configs/v71-*.yaml > "$V/logs/validate_configs.txt" 2>"$V/logs/validate_configs.err" || { cat "$V/logs/validate_configs.txt"; exit 1; }
fi
if want manifest; then
  timed manifest "$P" -m scout.train.v7_manifest --dir "$V" --version v71
fi
