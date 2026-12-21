#!/usr/bin/env bash
# Two-field training with 5 seeds: pooled training on fields A and B, and transfer
# A -> B and B -> A. The two U-Net-LSTM models only (the two most accurate on both
# fields). About 3.5 h on an 8 GB laptop GPU. Run from the repo root in Git Bash.
E=${WREN_ENV:-/c/Users/User/anaconda3/envs/tf210}   # set WREN_ENV to use another env
export PATH="$E/Library/bin:$E:$PATH"
PY="$E/python.exe"
COMMON="--folds 4 --epochs 120 --patience 12 --batch 8 --models unet_lstm_v2,unet_lstm_res"
OUT=artifacts/models/seeds
for s in 1 2 3 4 5; do
  a="$OUT/pooled_A/seed$s"; b="$OUT/pooled_B/seed$s"; mkdir -p "$a" "$b"
  [ -f "$b/cv_summary.csv" ] || { $PY scripts/train_multi.py --mode pooled $COMMON --seed $s --out-a "$a" --out-b "$b" > "$a/train.log" 2>&1; echo "$(date +%H:%M) pooled seed$s exit $?"; }
  for src in A B; do
    tgt=$([ $src = A ] && echo B || echo A); d="$OUT/transfer_${src}to${tgt}/seed$s"; mkdir -p "$d"
    [ -f "$d/cv_summary.csv" ] || { $PY scripts/train_multi.py --mode transfer --source $src $COMMON --seed $s --out "$d" > "$d/train.log" 2>&1; echo "$(date +%H:%M) transfer $src->$tgt seed$s exit $?"; }
  done
done
echo ALL TRANSFER DONE
