#!/usr/bin/env bash
# Run from a writable repository checkout. Never run training in a sealed snapshot.
set -euo pipefail
cd "$(dirname "$0")/.."
test -d _outputs/experiments/v01_20261216
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset RUHR_UM RUHR_COMMON P2_STATES P15_MAXITER P15_TRACE P15_MATRIX
(cd _outputs/experiments/v01_20261216 && sha256sum --quiet -c SHA256SUMS.txt)
if [[ ! -x .work/p15/pn-diag/bin/pnflow || ! -s .work/p2/Ruhr8/uniform_original_main/single.tsv ]]; then
    bash scripts/replay-p2.sh
fi
if ! python3 -c 'import torch, scipy, numpy; assert torch.__version__.split("+")[0]=="2.13.0" and scipy.__version__=="1.15.3" and numpy.__version__=="2.2.6"' 2>/dev/null; then
    uv venv --allow-existing --python 3.10 .work/p3/env
    uv pip install --python .work/p3/env/bin/python -r scripts/p3_requirements.txt
    export PATH="$PWD/.work/p3/env/bin:$PATH"
fi
python3 scripts/p2_freeze.py
python3 scripts/p3_data.py
mkdir -p .work/p3_v02 _reports/p3_v02
for s in AL AH Ruhr4 Ruhr8 BH BL; do
    for i in 0 1 2; do echo "$s:$i"; done
done | xargs -n1 -P "${P3_TRAIN_WORKERS:-5}" python3 -u scripts/v02_train.py
python3 scripts/v02_bulk.py
python3 scripts/v02_flow.py generate
python3 scripts/v02_flow.py solve
python3 scripts/v02_tables.py --write
python3 scripts/v02_tables.py
