#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .work
patch="$PWD/scripts/pnflow-audit.patch"
cd .work
rev=d3c65a6f9e4a87b5c790aac730c6e5a66410ffcc
if [[ ! -d pnflow ]]; then
    git clone https://github.com/ImperialCollegeLondon/pnflow
    git -C pnflow checkout "$rev"
fi
cd pnflow
test "$(git rev-parse HEAD)" = "$rev"
if ! git apply --unidiff-zero --reverse --check "$patch" 2>/dev/null; then git apply --unidiff-zero "$patch"; fi
export PATH="/usr/bin:$PATH" CMAKE_POLICY_VERSION_MINIMUM=3.5
make -j4
test -x bin/pnextract && test -x bin/pnflow
