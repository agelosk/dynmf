#!/bin/bash
# Trains and evaluates DynMF on the 8 D-NeRF scenes at 400x400.
#   bash scripts/dnerf.sh <dnerf_root> <output_root> [scene ...]
set -e
DATA=$1; OUT=$2; shift 2
SCENES=${@:-bouncingballs hellwarrior hook jumpingjacks lego mutant standup trex}
MOTION="--num_bases 64 --num_freqs 60 --basis_lr_init 8e-5 --basis_lr_final 8e-8 --motion_coeff_lr 8e-4"
for s in $SCENES; do
  # hellwarrior is trained and evaluated on a black background, all other scenes on white.
  bg=--white_background; [ "$s" = hellwarrior ] && bg=
  python train.py -s $DATA/$s -m $OUT/$s -r 2 $bg $MOTION
  python render.py -m $OUT/$s
done
python scripts/collect_results.py $OUT
