#!/usr/bin/env bash
set -euo pipefail

python train.py \
  --data-dir "${DATA_DIR}" \
  --output-dir runs/retiaf \
  --model retiaf \
  --pretrained checkpoints/RETFound_cfp_weights.pth \
  --epochs 100 \
  --batch-size 16 \
  --lr 1e-3 \
  --weight-decay 0.01 \
  --input-size 224 \
  --device cuda

