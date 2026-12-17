#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p _reports/p1
uv venv --allow-existing --python 3.11 .venv
uv pip install --python .venv/bin/python --no-deps -r scripts/requirements.txt
bash scripts/build.sh
for stage in download_data connectivity flow screen crosscheck verify occupancy summary; do
    log="$stage"
    if [[ "$stage" == "download_data" ]]; then log=download; fi
    if [[ "$stage" == "flow" ]]; then log=mini; fi
    .venv/bin/python -u "scripts/$stage.py" 2>&1 | sed "s/ *$//" | tee "_reports/p1/$log.log"
done
