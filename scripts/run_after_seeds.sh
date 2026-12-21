#!/usr/bin/env bash
# Transfer runs, then the aggregation of every seed design and the change-skill analysis.
E=${WREN_ENV:-/c/Users/User/anaconda3/envs/tf210}   # set WREN_ENV to use another env
bash scripts/run_transfer.sh
CUDA_VISIBLE_DEVICES=-1 $E/python.exe tools/aggregate_seeds.py > results/seeds_aggregate.log 2>&1
CUDA_VISIBLE_DEVICES=-1 $E/python.exe tools/change_skill.py > results/change_skill.log 2>&1
echo AFTER-SEEDS DONE
