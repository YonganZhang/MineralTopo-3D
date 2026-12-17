#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for s in AL AH BH BL Ruhr4 Ruhr8; do
    for m in majority nearest mps wgan mt00 mt01 mt10 mt11;do
        if [[ ! -s .work/p3/$s/$m.cost || ${P3_REFRESH:-0} == 1 ]]; then echo "$s $m"; fi
    done
done | xargs -r -P "${P3_COST_WORKERS:-2}" -n2 python3 scripts/p3_cost.py
python3 scripts/p3_cost.py
