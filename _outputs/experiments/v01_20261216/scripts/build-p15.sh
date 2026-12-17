#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
scripts="$PWD/scripts"
mkdir -p .work/p15
cd .work/p15
if [[ ! -d pn-diag ]]; then
    git clone --local ../pnflow pn-diag
    git -C pn-diag checkout d3c65a6f9e4a87b5c790aac730c6e5a66410ffcc
fi
(
    cd pn-diag
    test "$(git rev-parse HEAD)" = d3c65a6f9e4a87b5c790aac730c6e5a66410ffcc
    # The P2 insertion splits one P1.5 patch hunk. Unstack it before checking lower layers.
    if git apply --unidiff-zero --reverse --check "$scripts/pnflow-states.patch" 2>/dev/null; then
        git apply --unidiff-zero --reverse "$scripts/pnflow-states.patch"
    fi
    for file in pnflow-audit pnflow-flux pnflow-states; do
        patch="$scripts/$file.patch"
        if ! git apply --unidiff-zero --reverse --check "$patch" 2>/dev/null; then
            git apply --unidiff-zero "$patch"
        fi
    done
    cp -a ../../pnflow/{include,lib} .
    mkdir -p bin
    PATH="/usr/bin:$PATH" make -C src/pnm/pnflow -j4
    test -x bin/pnflow
)
if [[ ${WITH_LBPM:-0} != 1 ]]; then exit 0; fi
rev=38ebf790d671e24cf0a6fc888b0defe7fe5cfc00
if [[ ! -d LBPM ]]; then
    git clone https://github.com/OPM/LBPM
    git -C LBPM checkout "$rev"
fi
test "$(git -C LBPM rev-parse HEAD)" = "$rev"
# Upstream CMake derives target names from the path. Use an ASCII build tree.
if [[ ! -f lbdir || ! -f "$(cat lbdir)/CMakeLists.txt" ]]; then
    p=$(mktemp -d "${TMPDIR:-/tmp}/x01-color.XXXXXX")
    git -C LBPM archive HEAD | tar x -C "$p"
    echo "$p" >lbdir
fi
p=$(cat lbdir)
/usr/bin/cmake -S "$p" -B "$p/build" -DCMAKE_C_COMPILER=mpicc -DCMAKE_CXX_COMPILER=mpicxx \
    -DCMAKE_CXX_STANDARD=14 -DMPIEXEC=mpirun -DCMAKE_BUILD_TYPE=Release \
    -DUSE_NETCDF=0 -DUSE_SILO=0 -DUSE_HDF5=0 -DUSE_CUDA=0 -DUSE_TIMER=0
/usr/bin/cmake --build "$p/build" -j4 --target lbpm_color_simulator TestColorBubble
