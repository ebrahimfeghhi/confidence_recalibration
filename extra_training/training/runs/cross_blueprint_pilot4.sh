#!/bin/bash
# CROSS-BLUEPRINT PILOT, 4 structures spanning the cohort's token range (173/534/778/1070).
# Card 4 only. 6fy3 and 9o4n are left out on purpose: they are the two structures whose label
# merge is defective, and the pose pick reads DockQ.
cd /home/ebrahim/confidence_recalibration/extra_training
export CUDA_VISIBLE_DEVICES=4
export LAYERNORM_TYPE=openfold
exec /home/ebrahim/Protenix/.venv/bin/python -I run_logging/cross_blueprint_grid.py \
  --only 8b8i,8dfg,7quh,8u4q \
  --n-per-seed 3 \
  --out-dir training/fold/cross_blueprint_pilot4
