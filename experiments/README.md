# GPU experiments with the trained network

| Folder | What it does | Paper |
|---|---|---|
| `training/` | configuration and logs of experiment 06 (the trained network) | Section III, Table II |
| `full_grid_inference/` | condition A (original network) on the full 41 × 25 grid, 2015–2025 | control of the permutation |
| `permutation/` | donor-day permutation: ocean (O), atmosphere (T) or both (OT) taken from another year | Section IV, Figs. 3–4 |

`common.py` loads the experiment-06 checkpoint with its EMA weights after checking masks, invariants and
normalization against the IDs stored in the checkpoint, and holds the forward pass used by both scripts. Set
`CF_NETWORK` (the `network/` folder with `runs/checkpoints/experimento06/best_val_crps.pt`), `CF_DATA` (Zarr
stores) and, for the permutation, `CF_FULLGRID` (output of `full_grid_inference`). Method and checks:
`../docs/experiments.md`.

These scripts are the ones that produced the paper; only paths and file names were changed for the release
(`full_grid_inference.py` keeps only the condition the paper uses; see its header).
