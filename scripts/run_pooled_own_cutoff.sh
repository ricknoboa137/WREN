#!/usr/bin/env bash
# Pooled training on fields A and B, tested on field B only, so that the date cutoff of each
# fold is set by field B's own test block (in run_transfer.sh it is set by field A's earlier
# block, which removes field B's most recent samples). The two U-Net-LSTM models, 5 seeds.
E=/c/Users/User/anaconda3/envs/tf210
export PATH="$E/Library/bin:$E:$PATH"
PY="$E/python.exe"
COMMON="--folds 4 --epochs 120 --patience 12 --batch 8 --models unet_lstm_v2,unet_lstm_res"
OUT=artifacts/models/seeds
for s in 1 2 3 4 5; do
  b="$OUT/pooled_B_own_cutoff/seed$s"; mkdir -p "$b"
  [ -f "$b/cv_summary.csv" ] || { $PY scripts/train_multi.py --mode pooled --test-field B $COMMON --seed $s --out-b "$b" > "$b/train.log" 2>&1; echo "$(date +%H:%M) pooled B own cutoff seed$s exit $?"; }
done
echo ALL POOLED B DONE
