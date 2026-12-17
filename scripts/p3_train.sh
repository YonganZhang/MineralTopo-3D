#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for s in AL AH BH BL Ruhr4 Ruhr8; do
    for m in wgan mt00 mt01 mt10 mt11; do echo "$s:$m";done
done | xargs -P "${P3_TRAIN_WORKERS:-5}" -n1 python3 -u scripts/p3_train.py
