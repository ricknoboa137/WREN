#!/usr/bin/env bash
# Every design of the paper with 5 training seeds (seeds change only the training;
# the folds, including the random folds, are the same for all seeds).
# Run from the repo root in Git Bash. About 12 h on an 8 GB laptop GPU.
E=${WREN_ENV:-/c/Users/User/anaconda3/envs/tf210}   # set WREN_ENV to use another env
export PATH="$E/Library/bin:$E:$PATH"
PY="$E/python.exe"
COMMON="--folds 4 --epochs 120 --patience 12 --batch 8"
MAIN="unet_lstm_v2,convlstm,image_transformer,unet_lstm_res,unet_lstm_res_nogap"
ALL="unet_lstm_v2,convlstm,image_transformer,unet_lstm_res"
LEARNED="unet_lstm_v2,convlstm,image_transformer"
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
run cv            "$A" $MAIN    ""
run cv_sz24       "$B" $MAIN    ""
run cv_noweather      "$A" unet_lstm_v2,unet_lstm_res "--no-weather"
run cv_sz24_noweather "$B" unet_lstm_v2,unet_lstm_res "--no-weather"
run cv_random     "$A" $ALL     "--split random"
run cv_sz24_random "$B" $ALL    "--split random"
run cv_std            "$A" unet_lstm_v2,unet_lstm_res "--standardize-aux"
run cv_sz24_std       "$B" unet_lstm_v2,unet_lstm_res "--standardize-aux"
run cv_filled     "$A" $LEARNED "--loss filled"
run cv_sz24_filled "$B" $LEARNED "--loss filled"
echo ALL SEEDS DONE
