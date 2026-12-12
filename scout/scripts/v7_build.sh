#!/usr/bin/env bash
# Rebuild the v7 training data for one model from the stored rounds, CPU only (no model call, no paid service).
#
#   scout/scripts/v7_build.sh qwen|ministral [all|split|merged|supported|rows|audit|checks|manifest]
#
# Long: run it under systemd-run with a memory cap, for example
#   systemd-run --user --unit v7-qwen -p MemoryMax=8G nice -n 10 bash -c \
#       'scout/scripts/v7_build.sh qwen all > ~/.cache/halo-scout/v7/logs/build-qwen.log 2>&1'
# Steps write under ~/.cache/halo-scout/v7 (V7 to change it). merged and supported resume where they stopped; delete
# their outputs to rebuild them from nothing. Every step prints its wall time.
set -euo pipefail
MODEL=${1:?qwen or ministral}
STEP=${2:-all}
REPO=$(cd "$(dirname "$0")/.." && pwd)
C=${HALO_SCOUT_CACHE:-$HOME/.cache/halo-scout}
V=${V7:-$C/v7}
P=${PYTHON:-$C/venvs/main/bin/python}
HALO=${HALO_SRC:-$HOME/src/halo-private}
cd "$REPO"
export PYTHONPATH=$REPO
mkdir -p "$V/logs" "$V/work" "$V/pilot"
case "$MODEL" in
  qwen) D=$C/round2; PFX=qwen9b; X1=qwen9b_x1; X2=qwen9b_x2_t34; F=qwen9b_f2; CTRL=$D/qwen9b_c2.fit.rows.jsonl
        CFG=qwen3.5-9b ;;
  ministral) D=$C/ministral; PFX=ministral; X1=ministral_x1; X2=ministral_x2_t34; F=ministral_f1
             CTRL=$D/ministral_c2.fit.rows.jsonl; CFG=ministral3-8b ;;
  *) echo "model: qwen or ministral" >&2; exit 2 ;;
esac
want() { [ "$STEP" = all ] || [ "$STEP" = "$1" ]; }
timed() { local t0=$SECONDS; echo "== $1 $(date -Is)"; shift; "$@"; echo "== took $((SECONDS - t0)) s"; }

if want split; then
  timed split "$P" -m scout.train.v7_split --tasks "$C/train_fit.jsonl" --eval "$C/eval.jsonl" --dev "$C/dev.jsonl" \
      --out-dir "$V"
  (cat "$V/excluded_task_ids.txt"; "$P" -c "
import json, sys
for line in open(sys.argv[1]):
    print(json.loads(line)['id'])" "$C/dev.jsonl") | sort -u > "$V/excluded_all.txt"
  [ -f "$V/devpack_large/manifest.jsonl" ] || timed devpack "$P" -m scout.data.pack_eval --tasks "$V/dev_large.jsonl" \
      --out "$V/devpack_large" --workers 2
fi
if want merged; then
  for X in $X1 $X2; do
    timed "merged $X" "$P" -m scout.train.merged_turns --groups "$D/$X.groups.jsonl" \
        --coverage "$C/work-coverage/$X.coverage.jsonl" --tasks "$C/train.jsonl" --exclude "$V/excluded_all.txt" \
        --adapter "$MODEL" --out "$V/$X.merged.jsonl" --workdir "$V/work" --workers 4
  done
fi
if want supported; then
  timed "supported $F" "$P" -m scout.train.supported_answers --groups "$D/$F.groups.jsonl" --tasks "$C/train.jsonl" \
      --exclude "$V/excluded_all.txt" --adapter "$MODEL" --out "$V/$F.supported.jsonl" --workdir "$V/work" --workers 4
fi
if want rows; then
  timed rows "$P" -m scout.train.v7_rows --prefix "$PFX" --adapter "$MODEL" \
      --explore "$D/$X1.groups.jsonl" "$D/$X2.groups.jsonl" \
      --coverage "$C/work-coverage/$X1.coverage.jsonl" "$C/work-coverage/$X2.coverage.jsonl" \
      --merged "$V/$X1.merged.jsonl" "$V/$X2.merged.jsonl" --finals "$D/$F.groups.jsonl" \
      --supported "$V/$F.supported.jsonl" --control-source "$CTRL" --tasks "$C/train.jsonl" \
      --exclude "$V/excluded_all.txt" --out-dir "$V"
fi
if want audit; then
  timed audit "$P" -m scout.train.v7_audit \
      --rows "$V/${PFX}_v7.grpo.rows.jsonl" "$V/${PFX}_v7.sft.rows.jsonl" "$V/${PFX}_v7.control.rows.jsonl" \
      --groups "$D/$X1.groups.jsonl" "$D/$X2.groups.jsonl" "$D/$F.groups.jsonl" --tasks "$C/train.jsonl" \
      --exclude "$V/excluded_all.txt" --dev "$C/dev.jsonl" --eval "$C/eval.jsonl" --dev-large "$V/dev_large.jsonl" \
      --out "$V/${PFX}_v7.audit.json"
fi
if want checks; then
  # Halo's own rendering, on CPU: render failures and lengths (GRPO), trained span (SFT). Halo needs triton and
  # boto3 at import; the shared venv has neither, so VALIDATE_PATH may add unpacked wheels (not installed).
  HP=$HALO:${VALIDATE_PATH:-}
  for R in grpo control; do
    timed "check_rows $R" env PYTHONPATH="$HP" "$P" infra/modal/check_rows.py "$V/${PFX}_v7.$R.rows.jsonl" \
        --config "infra/modal/configs/v7-$CFG-$([ $R = grpo ] && echo reinforce || echo control).yaml" \
        --halo-src "$HALO" > "$V/logs/${PFX}.check_rows.$R.json" 2>/dev/null || { cat "$V/logs/${PFX}.check_rows.$R.json"; exit 1; }
  done
  for S in "$V"/${PFX}_v7.sft*.rows.jsonl; do
    case "$S" in *weighted*) continue ;; esac
    base=$(basename "$S" .rows.jsonl); kind=${base#${PFX}_v7.}
    # Ministral trains its SFT rows in two files, one per assistant marker (sft.inst, sft.tool); the joined file has none
    [ "$MODEL" = ministral ] && [ "$kind" = sft ] && continue
    cfg=infra/modal/configs/v7-$CFG-${kind//./-}.yaml
    timed "check_sft_rows $base" env PYTHONPATH="$HP" "$P" infra/modal/check_sft_rows.py "$S" --config "$cfg" \
        --halo-src "$HALO" > "$V/logs/$base.check_sft.json" 2>/dev/null || { cat "$V/logs/$base.check_sft.json"; exit 1; }
  done
  timed validate_configs env PYTHONPATH="$HP" "$P" infra/modal/validate_configs.py --halo-src "$HALO" \
      > "$V/logs/validate_configs.txt" 2>/dev/null || { cat "$V/logs/validate_configs.txt"; exit 1; }
fi
if want manifest; then
  timed manifest "$P" -m scout.train.v7_manifest --dir "$V"
fi
