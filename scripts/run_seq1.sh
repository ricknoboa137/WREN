#!/usr/bin/env bash
# One-image input (--seq 1): the four deep models with 5 seeds, one acquisition ahead,
# same settings as the main design of scripts/run_seeds.sh. Run from the repo root in Git Bash.
# Usage: scripts/run_seq1.sh A|B [env path]   (default: $WREN_ENV, else the laptop tf210 env)
E=${2:-${WREN_ENV:-/c/Users/User/anaconda3/envs/tf210}}
export PATH="$E/Library/bin:$E:$PATH"
PY="$E/python.exe"
COMMON="--folds 4 --epochs 120 --patience 12 --batch 8 --seq 1"
ALL="unet_lstm_v2,convlstm,image_transformer,unet_lstm_res"
B="--cache data/ndmi/ndmi_sz24.npz --weather-csv data/weather/pusztaszabolcs_weather_daily.csv --station Pusztaszabolcs"
OUT=artifacts/models/seeds
run () {  # design field-args
  for s in 1 2 3 4 5; do
    d="$OUT/$1/seed$s"; mkdir -p "$d"
    [ -f "$d/cv_summary.csv" ] && continue          # resume: skip finished runs
    $PY scripts/train_cv.py $COMMON --seed $s $2 --models $ALL --out "$d" > "$d/train.log" 2>&1; rc=$?
    echo "$(date +%H:%M) $1 seed$s exit $rc"
  done
}
case "$1" in
  A) run cv_seq1 "" ;;
  B) run cv_sz24_seq1 "$B" ;;
esac
echo "SEQ1 $1 DONE"
