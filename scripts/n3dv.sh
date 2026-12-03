#!/bin/bash
# Trains and evaluates DynMF on the N3DV scenes (1352x1014, cam00 held out).
#   bash scripts/n3dv.sh <n3dv_root> <output_root> [scene ...]
# Extract the frames first: python scripts/prepare_n3dv.py <n3dv_root>/<scene> ...
set -e
DATA=$1; OUT=$2; shift 2
SCENES=${@:-coffee_martini cook_spinach cut_roasted_beef flame_salmon_1 flame_steak sear_steak}
MOTION="--num_bases 32 --num_freqs 32 --basis_lr_init 8e-5 --basis_lr_final 8e-8 --motion_coeff_lr 8e-4"
for s in $SCENES; do
  python train.py -s $DATA/$s -m $OUT/$s --white_background $MOTION
  python render.py -m $OUT/$s
done
python scripts/collect_results.py $OUT
