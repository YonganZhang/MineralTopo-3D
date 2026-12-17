#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset RUHR_UM RUHR_COMMON P15_TRACE P15_MATRIX P15_MAXITER P2_STATES
mkdir -p .work/p2 _reports/p2
py=.venv/bin/python
if [[ ! -x "$py" ]]; then
    uv venv --python 3.11 .venv
    uv pip install --python "$py" --no-deps -r scripts/requirements.txt
fi
if [[ ! -x .work/pnflow/bin/pnextract ]]; then bash scripts/build.sh; fi
WITH_LBPM=0 bash scripts/build-p15.sh
# Use local volumes by default. The locked split pins each decoded input hash.
"$py" scripts/p2_prepare.py
"$py" scripts/p2_freeze.py | tee _reports/p2/freeze.log
"$py" scripts/p2_inputs.py | tee _reports/p2/embargo.log
"$py" scripts/p2_geometry.py | tee _reports/p2/geometry.log
"$py" scripts/p2_run.py | tee .work/p2/runs.log
"$py" scripts/p2_exposure.py
"$py" scripts/p2_support.py | tee _reports/p2/support.log
"$py" scripts/p2_summary.py | tee _reports/p2/audit.log
"$py" scripts/p2_verify.py | tee _reports/p2/verify.log
