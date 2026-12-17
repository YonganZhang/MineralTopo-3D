#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
g++ -std=c++17 -O3 -fPIC -shared scripts/p3_mps.cpp -o .work/p3/mps.so
for s in AL AH Ruhr4 Ruhr8 BH BL; do
    for m in majority nearest mps wgan mt00 mt01 mt10 mt11;do
        if [[ ! -s _reports/p3/$s/${m}_metrics.csv || ! -s .work/p3/$s/${m}_angles.npz || ! -s .work/p3/$s/${m}_tiles.npz || ${P3_REFRESH:-0} == 1 ]];then echo "$s $m";fi
    done
done|xargs -r -n2 -P "${P3_GEN_WORKERS:-6}" python3 -u scripts/p3_generate.py
