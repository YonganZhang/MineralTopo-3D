#!/usr/bin/env bash
set -euo pipefail

MODE="${1:---verify}"
echo "=== MineralTopo-3D One-Click Reproducibility Pipeline ($MODE) ==="

if [[ "$MODE" == "--verify" ]]; then
  echo "[1/3] Verifying sealed v01_20261216 archive checksums (379 files)..."
  (cd _outputs/experiments/v01_20261216 && sha256sum -c SHA256SUMS.txt --quiet)
  echo "  -> PASS (v01_20261216)"

  echo "[2/3] Verifying sealed v02_20261216 archive checksums (136 files)..."
  (cd _outputs/experiments/v02_20261216 && sha256sum -c SHA256SUMS.txt --quiet)
  echo "  -> PASS (v02_20261216)"

  echo "[3/3] Running independent offline numerical verification of all 6,912 draws & 144 summary rows..."
  python3 scripts/p3_verify.py
  echo "=== ALL OFFLINE VERIFICATIONS PASSED ==="
elif [[ "$MODE" == "--full" ]]; then
  echo "[1/3] Downloading public BGS (OGL v2.0) & DaRUS Ruhr (CC BY 4.0) 3D micro-CT volumes..."
  python3 scripts/download_data.py
  echo "[2/3] Running P2 frozen reference simulations..."
  bash scripts/replay-p2.sh
  echo "[3/3] Running P3 conditional reconstruction & two-phase uncertainty benchmark..."
  bash scripts/replay-p3.sh
  echo "=== FULL END-TO-END REPRODUCTION COMPLETED ==="
else
  echo "Usage: bash reproduce_all.sh [--verify | --full]"
  exit 2
fi
