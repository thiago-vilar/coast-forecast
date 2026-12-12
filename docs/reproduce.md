# Reproducing the paper

## Level 1 — the numbers (seconds, no data)

```bash
python analysis/check_paper_numbers.py          # writes results/paper_numbers.csv; exit code 1 if anything differs
```

## Level 2 — every table (CPU, 1–2 h)

1. Download the data record from Zenodo (doi:10.5281/zenodo.25135639) and unpack it into one folder, e.g. `data/`:
   `permutation_run/`, `tp_alvo_1959_2025.npz`, `series_caixas_1959_2025.npz`, `oras5_mensal_0p5.npz`,
   `oras5_sal_mld_0p5.npz`, `experiment06_blindtest_2022_2025.json`.
2. Check the files: `sha256sum -c MANIFEST.sha256` inside that folder.
3. `bash analysis/run_all.sh data/` rewrites `results/` and runs the number check.
4. `python figures/paper_figures.py` redraws Figs. 1–4 in Portuguese and English (Arial and Times New Roman fonts
   are read from `~/.fonts` or the folder in `CF_FONTS`).

## Level 3 — the network (GPU with bf16, ~24 GB)

1. Build the ERA5/ORAS5 Zarr stores described in `docs/data.md`.
2. `cd network && cp .env.cluster.example .env` and set `OAF_DATA_ROOT`.
3. Checks without GPU: `python scripts/preflight.py --stage transfer --env-mode cluster`.
4. Inference with the published weights: copy `best_val_crps.pt` to
   `network/runs/checkpoints/experimento06/` and run
   `python evaluate.py --checkpoint runs/checkpoints/experimento06/best_val_crps.pt --years 2015 2019 --env-mode cluster`
   (validation; the blind test also needs `--years 2022 2025 --i-am-opening-the-blind-test`), or
   `experiments/full_grid_inference/run_full_grid.sh` for the probabilities on the full grid.
5. Attribution: `experiments/permutation/run_permutation.sh` (needs the full-grid forecasts of step 4 for the
   numerical control of condition A).
6. Training from scratch: `experiments/training/README.md`.

The three GPU steps check, before running, that the masks, invariants, normalization and label contract match
the IDs stored in the checkpoint, and stop if anything differs.
