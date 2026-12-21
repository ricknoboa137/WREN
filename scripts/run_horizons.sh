#!/usr/bin/env bash
# Learned image forecasters with the extended weather vector (--aux v2: rain, the
# soil-moisture profile, the drought index, the water deficit and the revisit gap,
# standardized on the training samples), at horizons of 1, 2, 3, 4 and 6
# acquisitions, 5 seeds, the same walk-forward folds. Runs on the GPU.
# Run from the repo root in Git Bash. About 14 h on an 8 GB laptop GPU.
E=${WREN_ENV:-/c/Users/User/anaconda3/envs/tf210}   # set WREN_ENV to use another env
export PATH="$E/Library/bin:$E:$PATH"
PY="$E/python.exe"
COMMON="--folds 4 --epochs 120 --patience 12 --batch 8 --aux v2"
A=""
B="--cache data/ndmi/ndmi_sz24.npz --weather-csv data/weather/pusztaszabolcs_weather_daily.csv --station Pusztaszabolcs"
OUT=artifacts/models/seeds
run () {  # design field-args models extra
  for s in 1 2 3 4 5; do
    d="$OUT/$1/seed$s"; mkdir -p "$d"
    [ -f "$d/cv_summary.csv" ] && continue          # resume: skip finished runs
    $PY scripts/train_cv.py $COMMON --seed $s $2 --models $3 $4 --out "$d" > "$d/train.log" 2>&1
    echo "$(date +%H:%M) $1 seed$s exit $?"
  done
}
FAST="unet_lstm_v2,unet_lstm_res,image_transformer"
run v2_cv      "$A" "$FAST,convlstm" ""
run v2_cv_sz24 "$B" "$FAST,convlstm" ""
for h in 2 3 4 6; do
  run v2_cv_h$h      "$A" $FAST "--horizon $h"
  run v2_cv_sz24_h$h "$B" $FAST "--horizon $h"
done
for h in 2 3 4 6; do                                   # the slow model last
  run v2_cv_h${h}_convlstm      "$A" convlstm "--horizon $h"
  run v2_cv_sz24_h${h}_convlstm "$B" convlstm "--horizon $h"
done
echo HORIZONS DONE
