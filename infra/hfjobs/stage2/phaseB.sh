#!/bin/bash
# phaseB.sh MODEL...  (qwen and/or ministral): submit the seed-2 and H100 seed-0 confirmation evals on MN5, starting
# 2026-12-11 00:00:30, acc_training, two chains of three jobs per model (at most 4 of our GPUs at once).
# Worst case (time limits): Qwen 1.97 GPU-h, Ministral 2.25 GPU-h. Prints the job ids.
set -euo pipefail
for m in "$@"; do
  case $m in
    qwen) MODEL=Qwen/Qwen3.5-9B; SHIP=qwen-c1b1518; TD=00:22:00; TH=00:15:00; TL=00:22:00 ;;
    ministral) MODEL=mistralai/Ministral-3-8B-Instruct-2512-BF16; SHIP=ministral3-8b-current; TD=00:25:00; TH=00:15:00; TL=00:30:00 ;;
    *) echo "unknown $m" >&2; exit 2 ;;
  esac
  ssh -o BatchMode=yes marenostrum bash -s -- "$m" "$MODEL" "$SHIP" "$TD" "$TH" "$TL" <<'REMOTE'
set -euo pipefail
m=$1; MODEL=$2; SHIP=$3; TD=$4; TH=$5; TL=$6
W=/gpfs/scratch/nct_382/nct01323/halo-scout; cd $W
CODE=$W/code/scout-v9s2-f5d45fb92b22.tar.gz; B=2026-12-11T00:00:30
S=(sbatch --parsable -q acc_training --begin=$B --export=ALL,CODE_TAR=$CODE)
HO=(-- --bait-only --bait-goal-set heldout5)
a=$("${S[@]}" --time=$TD -J hs-ev-v9s2-$m-shipped-dev-s2 code/eval.sbatch --model $MODEL --adapter $W/adapters/$SHIP --name v9s2-$m-shipped-dev-s2 --pack $W/inputs/devpack.tar --seed 2)
b=$("${S[@]}" --time=$TD --dependency=afterany:$a -J hs-ev-v9s2-$m-c100-dev-s2 code/eval.sbatch --model $MODEL --adapter $W/adapters/v9s2-$m-c100 --name v9s2-$m-c100-dev-s2 --pack $W/inputs/devpack.tar --seed 2)
c=$("${S[@]}" --time=$TD --dependency=afterany:$b -J hs-ev-v9s2-$m-c100-dev-h100-s0 code/eval.sbatch --model $MODEL --adapter $W/adapters/v9s2-$m-c100 --name v9s2-$m-c100-dev-h100-s0 --pack $W/inputs/devpack.tar --seed 0)
d=$("${S[@]}" --time=$TH -J hs-ev-v9s2-$m-shipped-ho5-s2 code/eval.sbatch --model $MODEL --adapter $W/adapters/$SHIP --name v9s2-$m-shipped-ho5-s2 --pack $W/inputs/devpack.tar --seed 2 "${HO[@]}")
e=$("${S[@]}" --time=$TH --dependency=afterany:$d -J hs-ev-v9s2-$m-c100-ho5-s2 code/eval.sbatch --model $MODEL --adapter $W/adapters/v9s2-$m-c100 --name v9s2-$m-c100-ho5-s2 --pack $W/inputs/devpack.tar --seed 2 "${HO[@]}")
f=$("${S[@]}" --time=$TL --dependency=afterany:$e -J hs-ev-v9s2-$m-c100-large-h100-s0 code/eval.sbatch --model $MODEL --adapter $W/adapters/v9s2-$m-c100 --name v9s2-$m-c100-large-h100-s0 --pack $W/inputs/devpack_large.tar --seed 0)
echo "$m $a $b $c $d $e $f"
REMOTE
done
