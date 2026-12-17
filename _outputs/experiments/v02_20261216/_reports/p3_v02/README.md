# X01 incremental experiment records · v02_20261216

Keep the v01 and v02 directories together under the same parent. In the v02 directory run the following commands with CPython 3.10 and NumPy 2.2.6. The table checker reads v01 reference data and v02 results without raw images, training or external services.

```bash
(cd ../v01_20261216 && sha256sum --quiet -c SHA256SUMS.txt)
sha256sum -c SHA256SUMS.txt
sha256sum -c WEIGHTS.sha256
python3 -B scripts/v02_tables.py
```

From a separate writable **project checkout**, use `bash scripts/replay-v02.sh` for a full replay of the increment. The v01 README lists build dependencies. The script prepares P2 if needed, rebuilds conditioning tensors and checks that the original 24 ablation models reproduce exactly on this stack. It trains the 48 additional generators and uses the v01 network and solver protocol. It updates working copies of the v02 results and reuses previously computed responses keyed by core and exact angles. For fresh solves use a new checkout. No WGAN or full slicing matrix is retrained.

## Records

All CSV paths below are relative to `_reports/p3_v02/`. Each row labelled BGS is the equal-weight mean of AH, AL, BH and BL. Exclude these aggregate rows when counting individual ROIs. Ruhr4 and Ruhr8 cover the same rock. Six ROIs represent five cores.

- `seed_cells.csv` gives 72 ROI cells plus 12 BGS means. Each cell uses 30 draws on three equally spaced planes. Training preserves the original 1,200 updates and cycles the original 0/1/3/5 plane inputs. The initialization and sampling seeds are (1181, 91827), (1182, 91828) and (1183, 91829). Four models share initial parameters, donor, window and noise within each ROI and seed. Evaluation uses paired draw seeds 681300–681329. Original AH and Ruhr8 draws beyond 30 are excluded.
- `seed_stability.csv` records signed differences of errors and the factorial interaction mt11 − mt10 − mt01 + mt00. A negative pairwise difference means lower error for mt11. An absolute difference at most 1e−12 counts as a tie. Counts, directions and means across the three training seeds repeat on each of their three rows. Filter to seed_group 0 for one summary per contrast. Seed repetitions do not add independent cores.
- `transition_mae.csv` uses v01 draws only. It covers 288 ROI cells and 48 equal-core BGS means. The reference imbibition Sw at +500 kPa defines zero progress and Sw at −500 kPa defines unit progress. Use the inclusive 0.05–0.95 interval on the existing 1,001-point pressure grid for each ROI. Average pointwise absolute errors across that ROI's selected points and draws. BGS means average these four errors without pooling points. Each ROI's correlation across all 48 original method–condition cells is repeated on its rows. This post hoc sensitivity analysis leaves the primary full-grid MAE unchanged.
- `bulk_accuracy.csv` uses v01 three-plane reconstructions. Exclude all pore voxels and all observed planes. Each row describes one mineral. Overall accuracy and macro-F1 repeat within a method and ROI. Confusion matrices have truth on rows and predictions on columns. Compute each score per draw and then average by core. Support counts in the BGS rows sum the four cores. The scores give the cores equal weight.
- `weights_sha256.csv` records the new checkpoints, initial parameter hashes and shared sampling schedules. `solver_inputs.csv` counts unique inputs per ROI. The paired draw tables link each realization to its tile hash and angle key. Per-core archives contain tile codes, confusion matrices, angle vectors in degrees, a v01 reuse flag, and response vectors with endpoint oil fraction followed by 1,001 ascending-pressure water saturations. All estimates are conditional on the fixed quasi-static solver and assigned wettability.
