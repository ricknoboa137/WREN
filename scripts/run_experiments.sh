#!/usr/bin/env bash
# All training runs reported in the paper, in order. Run from the repo root in Git Bash.
# The tf210 env only sees the GPU when its Library/bin is on PATH.
set -e
E=${WREN_ENV:-/c/Users/User/anaconda3/envs/tf210}   # set WREN_ENV to use another env
export PATH="$E/Library/bin:$E:$PATH"
PY="$E/python.exe"
COMMON="--folds 4 --epochs 120 --patience 12 --batch 8 --seed 42"
ALL="unet_lstm_v2,convlstm,image_transformer,unet_lstm_res"
mkdir -p artifacts/models

# 1. Main result: walk-forward CV, masked loss (Csolnok field)
$PY scripts/train_cv.py $COMMON --models $ALL --out artifacts/models/cv > artifacts/models/cv_run.log 2>&1
# 2. Leakage: the same models on shuffled sample folds
$PY scripts/train_cv.py $COMMON --models $ALL --split random --out artifacts/models/cv_random > artifacts/models/cv_random.log 2>&1
# 3. Masking in training: every pixel of the window in the loss
$PY scripts/train_cv.py $COMMON --models unet_lstm_v2,convlstm,image_transformer --loss filled --out artifacts/models/cv_filled > artifacts/models/cv_filled.log 2>&1
# 4. Second field (SZ-24, Seregelyes) with the nearest station of the same network
$PY scripts/train_cv.py $COMMON --models $ALL --cache data/ndmi/ndmi_sz24.npz \
    --weather-csv data/weather/pusztaszabolcs_weather_daily.csv --station Pusztaszabolcs \
    --out artifacts/models/cv_sz24 > artifacts/models/cv_sz24.log 2>&1
echo FIELD A AND MAIN RUNS DONE

# 5-6. The two evaluation-design experiments on the second field
SZ="--cache data/ndmi/ndmi_sz24.npz --weather-csv data/weather/pusztaszabolcs_weather_daily.csv --station Pusztaszabolcs"
$PY scripts/train_cv.py $COMMON --models $ALL --split random $SZ --out artifacts/models/cv_sz24_random > artifacts/models/cv_sz24_random.log 2>&1
$PY scripts/train_cv.py $COMMON --models unet_lstm_v2,convlstm,image_transformer --loss filled $SZ --out artifacts/models/cv_sz24_filled > artifacts/models/cv_sz24_filled.log 2>&1
echo FIELD B EXPERIMENTS DONE
