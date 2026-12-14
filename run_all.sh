#!/usr/bin/env bash
# Reproduces every number in the paper (about 1.5-2.5 h on one CPU core).
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONHASHSEED=0
python src/encoder.py
python src/baselines.py
python src/train.py --variants comment context multitask --save-models
python src/train.py --variants multitask_fgm --seeds 1
python src/evaluate.py
