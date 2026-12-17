# X01 · Conditional mineral reconstruction on fixed pore geometries

This repository contains the MineralTopo-3D benchmark, comparison methods and quasi-static pore-network simulations. Start with the [main results](_reports/p3/main.csv) or [individual test cores](_reports/p3/per_core.csv). The CPU audit runs on the bundled experimental records.

## Computer Code Availability

| Item | Details |
| --- | --- |
| Software | X01, release `v01_20261216` (16 December 2026) |
| Access | Source, pinned dependencies, 30 trained generators, per-draw scores and solver responses are distributed together in this repository. No public code DOI or remote URL has been assigned in this checkout. |
| Version identity | The release manifest records the full Git revision for the code and the accepted experimental records from `0b31636d499eb645a55e8b8111e2690f015532ac`. |
| Languages and platform | Python, Bash and C++17 on x86-64 Linux. The reference runs used CPU execution on AMD EPYC 9454 hardware and GCC 11.4. |
| Licensing | [MIT](LICENSE) for original code. The Imperial solver retains its [upstream notice](scripts/pnflow-license.txt). The source datasets have separate licences and credits below. |

## Verify the results offline

Run from the repository root or the root of the extracted release. Use ordinary Python with assertions enabled. The audit requires only Python and NumPy. The tested combination is CPython 3.10.12 with NumPy 2.2.6. For a new environment, install NumPy once with `python3 -m pip install numpy==2.2.6` before disconnecting.

```bash
python3 scripts/p3_verify.py
```

The final line should read

```text
PASS 6912 draws, 3469 distinct inputs, 30 checkpoints, 288 cells and 144 aggregate rows. Flow verified: True
```

This checks the locked split, generator records, archived tile codes, angle fingerprints, responses and summaries. It also compares 4,202 Ruhr throat rankings against direct edge deletion. No raw images, network access, PyTorch, GPU or compiled flow solver are needed. Run `python3 scripts/p2_verify.py` to check the archived networks and 234 reference runs. For the regression tests, install pytest separately and run `python3 -m pytest -q tests`.

### Rebuild the main table

Choose a new output path. The command checks all columns against the reference before writing and refuses to overwrite an existing file.

```bash
out=$(mktemp -d)
python3 -B scripts/rebuild_main.py --output "$out/main.csv"
cmp _reports/p3/main.csv "$out/main.csv"
```

The rebuild reads the per-draw metric CSVs, the archived `responses.npz` files, the P2 reference curves and the recorded costs. It computes per-core scores first, then gives each BGS core equal weight. The script checks numeric agreement with absolute tolerance 1e-12 and relative tolerance 1e-11. The additional byte comparison above is for the reference environment. Omit `--output` for a read-only comparison. Timings in this table are the original measurements.

### Check the frozen release

In the project checkout, enter `_outputs/experiments/v01_20261216/`. If using a standalone snapshot, start in the directory containing `MANIFEST.json`.

```bash
sha256sum -c SHA256SUMS.txt
sha256sum -c WEIGHTS.sha256
```

`LEDGERS.csv` indexes all 102 experimental CSVs by phase, path, row count and digest. `WEIGHTS_SHA256.csv` identifies each core, model, file size and digest. `MANIFEST.json` lists the payload and the three indexes. The main checksum file covers the manifest and every payload file. The creation script exports committed files only, checks the accepted experiment revision and refuses to replace an existing version. Local read-only modes can change during Git checkout. Use the checksums and Git revision to verify a copy.

## Replay from the public volumes

Use a fresh writable checkout for each replay. These commands update working results under `_reports/`, with caches under `.work/`. Keep the frozen release intact. Raw volumes are fetched from the repositories credited below and checked against [data/splits.json](data/splits.json). Replaying from source requires network access on first use.

- Install Bash, Git, curl, GNU Make, CMake, a C/C++ toolchain with C++17 support, libarchive with RAR support, GNU coreutils and `uv`. Use a writable temporary directory that permits execution.
- The P2 bootstrap creates a Python 3.11 environment in `.venv` with [locked dependencies](scripts/requirements.txt), including PoreSpy 3.3.1 and OpenPNM 3.6.6. Leave this path free for the bootstrap. The production networks use [Imperial pnextract and pnflow](https://github.com/ImperialCollegeLondon/pnflow/tree/d3c65a6f9e4a87b5c790aac730c6e5a66410ffcc) with the local audit, flux and state patches.
- P3 uses Python 3.10, NumPy 2.2.6, SciPy 1.15.3 and PyTorch 2.13.0. The script provisions [this stack](scripts/p3_requirements.txt) in `.work/p3/env` when the active packages differ.
- For a full CPU replay, budget 8 CPU threads, 16–32 GiB RAM and at least 25 GiB free disk space for inputs, builds, packages and caches. These are planning estimates. The maximum [measured process peak](_reports/p3/cost.csv) for the three-slice dense decoding benchmark was 1,364.6 MiB. Parallel workers, data loading and extraction add to the total. The scripts run on CPU and require no GPU.

For the standard replay using the saved generators, run

```bash
bash scripts/replay-p3.sh
```

The script runs P2 automatically when the required networks and solver are absent. It then prepares geometry and observations, regenerates predictions, solves unique angle vectors and writes the tables. To train all 30 generators again, run the following in a separate fresh checkout. The lower worker counts reduce simultaneous memory use.

```bash
P3_RETRAIN=1 P3_TRAIN_WORKERS=2 P3_GEN_WORKERS=2 P3_COST_WORKERS=1 P3_SOLVERS=2 \
  bash scripts/replay-p3.sh
```

Training uses 1,200 updates per generator. Hardware, library builds, timings and stochastic optimization can affect rerun files. Compare numerical metrics separately from timing fields. The frozen checksums identify the distributed records.

To reproduce just the reference simulations, run `bash scripts/replay-p2.sh`. The earlier screening stages use `bash scripts/replay.sh` and `bash scripts/replay-p15.sh`. Historical DRP probes and the LBPM CPU smoke test are opt-in diagnostics for those early stages via `WITH_DRP=1` and `WITH_LBPM=1`, respectively. LBPM also needs MPI. Neither diagnostic is required by the P2 or P3 pipeline.

## Reading the tables

- [P1](_reports/p1/results.csv) and [P1.5](_reports/p1_5/ruhr4/results.csv) record paired mineral swaps and resolution checks. [P2](_reports/p2/summary.csv) defines the solver references. The full-volume labels are used for evaluation and simulation of observations. Training uses only permitted donor locations.
- [P3 design](_reports/p3/design.csv) lists native z planes. Conditions 0, 1, 3 and 5 are equally spaced. The other two use three random planes or three planes selected from geometry alone. Methods include a training-set majority baseline, nearest-plane interpolation, conditional MPS, conditional WGAN-GP and four MineralTopo-3D variants. In `mtXY`, X enables wall supervision and Y enables high-loss throat weighting. See [factorial contrasts](_reports/p3/factorial.csv) and [class scores](_reports/p3/per_class.csv).
- The main analysis uses 6,552 draws, one per deterministic cell and 30 per stochastic cell. Another 360 draws extend the three-plane AH and Ruhr8 checks to 60. See [stability](_reports/p3/stability.csv), [per-draw flow scores](_reports/p3/flow_draws.csv) and [solver counts](_reports/p3/solver.csv). Repeated draws share a core and fixed weights.
- Oil endpoint and water saturation are fractions. The common imbibition grid spans −500 to +500 kPa in 1 kPa increments. The model uses area-weighted cosines of assigned contact angles and a 100-iteration solver setting. The curves are simulated responses under that protocol. Water relative permeability is excluded. BGS has limited minority-mineral exposure at the mapped walls, so interpret wall error alongside the majority baseline and solid Macro-F1.

## Data sources and acknowledgements

**BGS carbonate** · [DOI 10.5285/52b08e7f-9fba-40a1-b0b5-dda9a3c83be2](https://doi.org/10.5285/52b08e7f-9fba-40a1-b0b5-dda9a3c83be2) · [Open Government Licence v2.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/2/). Contains data supplied by UKRI. The first segmented scans of AH, AL, BH and BL at 5.2 µm are cropped to central 256³ volumes. Label 0 is excluded. The solver uses the native y axis and the benchmark holds out one core at a time.

> Imperial College London gratefully acknowledge permission to publish and funding from the Qatar Carbonates and Carbon Storage Research Centre (QCCSRC), provided jointly by Qatar Petroleum, Shell, and Qatar Science & Technology Park. Qatar Petroleum remain copyright owner.

**DaRUS Ruhr sandstone** · Martin Balcewicz, Matthias Ruf, Holger Steeb and Erik H. Saenger, *Digital rock physics: A geological driven workflow for the segmentation of anisotropic Ruhr sandstone: segmented subvolumes*, version 1.0. [DOI 10.18419/DARUS-1435](https://doi.org/10.18419/DARUS-1435) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The 4 and 8 µm segmentations share a physical test region and exclusion buffer. We crop the volumes, merge labels 1 and 2 for the pore mask and use the native x axis. The two resolutions represent the same rock.

[Data inventory](data/manifest.json) records source links, checksums, label maps and historical failed acquisition attempts. [Frozen splits](data/splits.json) specify exact bounds, transforms, folds and input hashes. The original volumes remain with their data providers.
