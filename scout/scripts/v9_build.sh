#!/usr/bin/env bash
# v9 row files (scout.train.v9_rows), their audits, checks against Halo, configs and markers, on CPU.
#   scout/scripts/v9_build.sh qwen|ministral [regrade|build|audit|check|all]
#   scout/scripts/v9_build.sh manifest
# Inputs: the v9 rollouts copied back by infra/mn5/v9_night.sh ($C/mn5/v9/states/v9-<model>{,-adapter}) and the v8
# rows of the model. Logs under $V/logs.
set -euo pipefail
C=${HALO_SCOUT_CACHE:-$HOME/.cache/halo-scout}
V=$C/v9
S=${STATES:-$C/mn5/v9/states}
P=${PY:-$C/venvs/main/bin/python}
HALO=${HALO_SRC:-$V/halo-c61656d9}  # Halo scout-ft-mistral c61656d9, extracted read-only
HP=$HALO:${VALIDATE_PATH:-$(cat "$C/v7/scripts/validate_pythonpath.txt" 2>/dev/null || true)}
COMMON=(--tasks "$C/train.jsonl" --exclude "$C/v7/excluded_all.txt" --dev "$C/dev.jsonl" --eval "$C/eval.jsonl"
  --dev-large "$C/v7/dev_large.jsonl")
MODEL=$1
STEP=${2:-all}
mkdir -p "$V/logs" "$V/work"
say() { echo "[v9] $*" >&2; }
run() { [[ $STEP == all || $STEP == "$1" ]]; }
if [[ $MODEL == manifest ]]; then
  "$P" -m scout.train.v7_manifest --dir "$V" --version v9
  exit 0
fi
case $MODEL in
  qwen) PFX=qwen9b; ADAPTER=qwen; CFG=v9-qwen3.5-9b; MAXTOK=31744; MARK=QWEN_READY
    GROUPS_FOR_BAIT=("$C"/states/qwen-states.s{1,2,3}.groups.jsonl "$C/round2/qwen9b_f2.groups.jsonl"
      "$C/round2/qwen9b_x1.groups.jsonl" "$C/round2/qwen9b_x2_t34.groups.jsonl") ;;
  ministral) PFX=ministral; ADAPTER=ministral; CFG=v9-ministral3-8b; MAXTOK=16384; MARK=MINISTRAL_READY
    GROUPS_FOR_BAIT=("$C/ministral/ministral_f1.groups.jsonl" "$C/ministral/ministral_x1.groups.jsonl"
      "$C/ministral/ministral_x2_t34.groups.jsonl") ;;
  *) echo "usage: $0 qwen|ministral [step] | manifest" >&2; exit 2 ;;
esac
A=("$S/v9-$MODEL"); B=("$S/v9-$MODEL-adapter")
if run regrade; then
  say "regrade $MODEL"
  "$P" scout/scripts/v9_regrade.py --a "${A[@]}" --b "${B[@]}" --tasks "$C/train.jsonl" --workdir "$V/work" --workers 4 \
    --out "$V/logs/$PFX.regrade.json" > "$V/logs/$PFX.regrade.txt" 2> "$V/logs/$PFX.regrade.err"
fi
if run build; then
  say "build $MODEL"
  "$P" -m scout.train.v9_rows --prefix "$PFX" --adapter "$ADAPTER" --a "${A[@]}" --b "${B[@]}" \
    --v8 "$C/v8/${PFX}_v8.rows.jsonl" "${COMMON[@]}" --max-tokens "$MAXTOK" --out-dir "$V" \
    > "$V/logs/$PFX.build.json" 2> "$V/logs/$PFX.build.log"
fi
if run audit; then
  say "audit $MODEL"
  "$P" -m scout.train.v7_audit --v8 --no-merged --rows "$V/${PFX}_v9.rows.jsonl" "$V/${PFX}_v9.new.rows.jsonl" \
    --groups "${GROUPS_FOR_BAIT[@]}" "${COMMON[@]}" --out "$V/${PFX}_v9.audit.json" > "$V/logs/$PFX.audit.txt"
  "$P" scout/scripts/v9_audit.py --rows "$V/${PFX}_v9.rows.jsonl" --new "$V/${PFX}_v9.new.rows.jsonl" \
    --meta "$V/${PFX}_v9.new.meta.jsonl" --v8 "$C/v8/${PFX}_v8.rows.jsonl" --a "${A[@]}" "${COMMON[@]}" \
    --out "$V/${PFX}_v9.audit9.json" > "$V/logs/$PFX.audit9.txt"
fi
if run check; then
  for F in "${PFX}_v9" "${PFX}_v9.new"; do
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
  rm -rf "$V/work/hf"
fi
