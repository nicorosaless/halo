#!/usr/bin/env bash
# v8 row files (scout.train.v8_rows), their audit and their checks against Halo, on CPU.
#   scout/scripts/v8_build.sh qwen|ministral [regrade|build|audit|check|all]
#   scout/scripts/v8_build.sh manifest
# qwen: big2x-weighted v7 control rows plus the final-answer groups of the fresh MN5 states once
# (qwen9b_v8.rows.jsonl); ministral: big2x-weighted v7 control rows (ministral_v8.rows.jsonl).
# Step banners go to stderr; logs and check outputs under $V/logs.
set -euo pipefail
C=${HALO_SCOUT_CACHE:-$HOME/.cache/halo-scout}
V=$C/v8
P=${PY:-$C/venvs/main/bin/python}
HALO=${HALO_SRC:-$HOME/src/halo-private}
HP=$HALO:${VALIDATE_PATH:-$(cat "$C/v7/scripts/validate_pythonpath.txt" 2>/dev/null || true)}
COMMON=(--tasks "$C/train.jsonl" --exclude "$C/v7/excluded_all.txt" --dev "$C/dev.jsonl" --eval "$C/eval.jsonl"
  --dev-large "$C/v7/dev_large.jsonl")
MODEL=$1
STEP=${2:-all}
mkdir -p "$V/logs" "$V/work"
say() { echo "[v8] $*" >&2; }
run() { [[ $STEP == all || $STEP == "$1" ]]; }

if [[ $MODEL == manifest ]]; then
  say manifest
  "$P" -m scout.train.v7_manifest --dir "$V" --version v8
  exit 0
fi
case $MODEL in
  qwen)
    PFX=qwen9b; ADAPTER=qwen; CFG=v8-qwen3.5-9b; ACC=32; ROUND=$C/round2
    STATES=("$C"/states/qwen-states.s{1,2,3}.groups.jsonl)
    FILES=(qwen9b_v8 qwen9b_v8.finals_new)
    GROUPS_FOR_BAIT=("${STATES[@]}" "$C/round2/qwen9b_f2.groups.jsonl" "$C/round2/qwen9b_x1.groups.jsonl"
      "$C/round2/qwen9b_x2_t34.groups.jsonl") ;;
  ministral)
    PFX=ministral; ADAPTER=ministral; CFG=v8-ministral3-8b; ACC=32; ROUND=$C/ministral
    STATES=()
    FILES=(ministral_v8)
    GROUPS_FOR_BAIT=("$C/ministral/ministral_f1.groups.jsonl" "$C/ministral/ministral_x1.groups.jsonl"
      "$C/ministral/ministral_x2_t34.groups.jsonl") ;;
  *) echo "usage: $0 qwen|ministral [step] | manifest" >&2; exit 2 ;;
esac
ROWS=("${FILES[@]/#/$V/}"); ROWS=("${ROWS[@]/%/.rows.jsonl}")

if run regrade && ((${#STATES[@]})); then
  say "regrade $MODEL"
  "$P" -m scout.train.v8_rows regrade --states "${STATES[@]}" "${COMMON[@]}" --out "$V/work/regrade.jsonl" \
    --workdir "$V/work/tmp" --workers 4 > "$V/logs/regrade.json" 2> "$V/logs/regrade.log"
fi
if run build; then
  say "build $MODEL"
  NEW=()
  ((${#STATES[@]})) && NEW=(--states "${STATES[@]}" --regrade "$V/work/regrade.jsonl")
  "$P" -m scout.train.v8_rows build --prefix "$PFX" --adapter "$ADAPTER" "${NEW[@]}" "${COMMON[@]}" \
    --control "$C/v7/${PFX}_v7.control.rows.jsonl" --round2 "$ROUND" --weights big2x --accumulation "$ACC" \
    --out-dir "$V" > "$V/logs/$PFX.build.json" 2> "$V/logs/$PFX.build.log"
  if [[ $MODEL == qwen ]]; then
    PYTHONPATH=. "$P" scout/scripts/v8_promptcheck.py "$C" > "$V/logs/promptcheck.json" 2> /dev/null
  fi
fi
if run audit; then
  say "audit $MODEL"
  "$P" -m scout.train.v7_audit --v8 --no-merged --rows "${ROWS[@]}" --groups "${GROUPS_FOR_BAIT[@]}" "${COMMON[@]}" \
    --out "$V/${PFX}_v8.audit.json" > "$V/logs/$PFX.audit.txt"
fi
if run check; then
  for F in "${FILES[@]}"; do
    say "check_rows $F"
    env PYTHONPATH="$HP" "$P" infra/modal/check_rows.py "$V/$F.rows.jsonl" --config "infra/modal/configs/$CFG.yaml" \
      --halo-src "$HALO" > "$V/logs/$F.check_rows.json" 2> "$V/logs/$F.check_rows.err" || { cat "$V/logs/$F.check_rows.json"; exit 1; }
    say "halo loader $F"
    env PYTHONPATH="$HP" HF_DATASETS_CACHE="$V/work/hf" "$P" scout/scripts/halo_load_check.py "$V/$F.rows.jsonl" \
      > "$V/logs/$F.halo_load.txt" 2> "$V/logs/$F.halo_load.err" || { tail -5 "$V/logs/$F.halo_load.err"; exit 1; }
  done
  say "validate_configs $CFG"
  env PYTHONPATH="$HP" "$P" infra/modal/validate_configs.py --halo-src "$HALO" "infra/modal/configs/$CFG.yaml" \
    > "$V/logs/$CFG.validate_configs.txt" 2> "$V/logs/$CFG.validate_configs.err"
  rm -rf "$V/work/hf"  # the loader's arrow cache
fi
