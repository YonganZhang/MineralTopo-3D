#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
unset RUHR_UM RUHR_COMMON P2_STATES P15_MAXITER P15_TRACE P15_MATRIX
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p .work/p3 _reports/p3
if [[ ! -x .work/p15/pn-diag/bin/pnflow || ! -s .work/p2/Ruhr8/uniform_original_main/single.tsv ]]; then
    bash scripts/replay-p2.sh
fi
if ! python3 -c 'import torch, scipy,numpy; assert torch.__version__.split("+")[0]=="2.13.0" and scipy.__version__=="1.15.3" and numpy.__version__=="2.2.6"' 2>/dev/null; then
    uv venv --allow-existing --python 3.10 .work/p3/env
    uv pip install --python .work/p3/env/bin/python -r scripts/p3_requirements.txt
    export PATH="$PWD/.work/p3/env/bin:$PATH"
fi
python3 scripts/p2_freeze.py
python3 scripts/p3_geometry.py AL AH BH BL Ruhr4 Ruhr8 Ruhr4_train Ruhr8_train
python3 scripts/p3_data.py
if [[ ${P3_RETRAIN:-0} == 1 ]]; then export P3_REFRESH=1; fi
bash scripts/p3_train.sh
bash scripts/p3_generate.sh
bash scripts/p3_cost.sh
python3 -u scripts/p3_flow.py | tee .work/p3/flow.log
python3 scripts/p3_summary.py
python3 scripts/p3_pack.py
python3 scripts/p3_verify.py | tee _reports/p3/audit.log
