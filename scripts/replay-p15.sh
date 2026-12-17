#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset RUHR_UM RUHR_COMMON P15_MATRIX P15_TRACE P15_MAXITER
if [[ ! -f .work/runs/ruhr/weak_original/input.dat || ! -x .work/pnflow/bin/pnflow ]]; then
    bash scripts/replay.sh
fi
out=_reports/p1_5
mkdir -p "$out"/{ruhr4,ruhr8-common}
bash scripts/build-p15.sh
py=.venv/bin/python
# Probes report network failures. They do not constitute downloaded data.
if [[ ${WITH_DRP:-0} == 1 ]]; then
    bash scripts/drp-probe.sh >"$out/local-diagnostic.log" || echo "See DRP diagnostic log"
    "$py" scripts/drp_files.py
fi
"$py" scripts/bgs.py
"$py" scripts/bgs_check.py
for sample in ruhr4 ruhr8-common; do
    (
        if [[ "$sample" == ruhr4 ]]; then export RUHR_UM=4; else export RUHR_COMMON=1; fi
        for stage in screen verify occupancy summary; do
            "$py" -u "scripts/$stage.py" 2>&1 | sed "s/ *$//" | tee "$out/$sample/$stage.log"
        done
    )
done
for cap in 0 100 300; do "$py" scripts/flux.py "$cap"; done
"$py" scripts/flux_reference.py
if [[ ${WITH_LBPM:-0} == 1 ]]; then "$py" scripts/lbpm-smoke.py; fi
