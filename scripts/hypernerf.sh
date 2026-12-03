#!/bin/bash
# Trains and evaluates DynMF on the HyperNeRF vrig scenes (images at half resolution).
#   bash scripts/hypernerf.sh <hypernerf_root> <output_root> [scene ...]
set -e
DATA=$1; OUT=$2; shift 2
SCENES=${@:-3dprinter broom chicken peel-banana}
MOTION="--num_bases 32 --num_freqs 32 --basis_lr_init 8e-5 --basis_lr_final 8e-8 --motion_coeff_lr 8e-4"
for s in $SCENES; do
  python train.py -s $DATA/$s -m $OUT/$s --white_background $MOTION
  python render.py -m $OUT/$s
done
python scripts/collect_results.py $OUT
