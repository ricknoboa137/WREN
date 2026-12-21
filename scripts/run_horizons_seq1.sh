#!/usr/bin/env bash
# One-image input (--seq 1) for the horizon benchmark: the four deep models with the
# extended weather vector (--aux v2), at horizons of 1, 2, 3, 4 and 6 acquisitions, 5 seeds,
# same settings as scripts/run_horizons.sh. Run from the repo root in Git Bash.
E=${WREN_ENV:-/c/Users/User/anaconda3/envs/tf210}   # set WREN_ENV to use another env
export PATH="$E/Library/bin:$E:$PATH"
PY="$E/python.exe"
COMMON="--folds 4 --epochs 120 --patience 12 --batch 8 --aux v2 --seq 1"
A=""
B="--cache data/ndmi/ndmi_sz24.npz --weather-csv data/weather/pusztaszabolcs_weather_daily.csv --station Pusztaszabolcs"
OUT=artifacts/models/seeds
run () {  # design field-args models extra
  for s in 1 2 3 4 5; do
    d="$OUT/$1/seed$s"; mkdir -p "$d"
    [ -f "$d/cv_summary.csv" ] && continue          # resume: skip finished runs
    $PY scripts/train_cv.py $COMMON --seed $s $2 --models $3 $4 --out "$d" > "$d/train.log" 2>&1; rc=$?
    echo "$(date +%H:%M) $1 seed$s exit $rc"
  done
}
ALL="unet_lstm_v2,unet_lstm_res,image_transformer,convlstm"
run v2_cv_seq1      "$A" $ALL ""
run v2_cv_sz24_seq1 "$B" $ALL ""
for h in 2 3 4 6; do
  run v2_cv_seq1_h$h      "$A" $ALL "--horizon $h"
  run v2_cv_sz24_seq1_h$h "$B" $ALL "--horizon $h"
done
echo HORIZONS SEQ1 DONE
