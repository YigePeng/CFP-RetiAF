#!/usr/bin/env bash
set -euo pipefail

python infer.py \
  --input-dir "${INPUT_DIR}" \
  --clinical-csv "${CLINICAL_CSV}" \
  --retiaf-checkpoint checkpoints/retiaf_checkpoint-best.pth \
  --hybrid-checkpoint checkpoints/hybrid_retiaf_checkpoint-best.pth \
  --output-dir results/inference \
  --batch-size 16 \
  --device cuda

