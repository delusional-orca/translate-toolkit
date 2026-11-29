#!/usr/bin/env bash
# Full pipeline for every language. Run on a GPU machine (Colab/Kaggle).
set -e
for L in es fr it de hi; do
  python scripts/prepare_data.py --lang $L --max-train 50000
  python scripts/evaluate.py --lang $L --which base
  python scripts/train.py --lang $L --epochs 2
  python scripts/evaluate.py --lang $L --which finetuned
  python scripts/quantize.py --lang $L
done
