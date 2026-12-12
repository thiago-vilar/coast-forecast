# Experiments, in the order they were run

| Step | Folder / script | Where | Output | Used in the paper |
|---|---|---|---|---|
| 1. Data extraction for the statistics | `data_preparation/01–04` | CPU | box series, target rain, ORAS5 fields | Figs. 1, 4; GAM; PERMANOVA |
| 2. Training of experiment 06 | `network/run_pipeline.py` (`experiments/training`) | 1 GPU, 299 h | `best_val_crps.pt` (epoch 21), evaluation JSONs | everything |
| 3. Validation, calibration and blind test | `network/evaluate.py` (inside step 2) | GPU | `experimento06_{validation,calibration,blindtest}*.json` | Table II, Fig. 3, RPS by lead |
| 4. Full-grid inference, condition A | `experiments/full_grid_inference` | GPU, ~40–55 h | forecasts on 41 × 25 cells, 2015–2025 | control of step 5 |
| 5. Donor-day permutation | `experiments/permutation` | GPU, ~11 h | `permutation_run/` (3872 issues × A, O, T, OT) | Figs. 3–4, Shapley, four versions |
| 6. Statistics | `analysis/a01–a08` | CPU, 1–2 h | `results/*.csv` | all tables and numbers |
| 7. Figures | `figures/paper_figures.py` | CPU | Figs. 1–4 (PT, EN) | figures |

## Splits and leakage control

Training 1960–2014; validation 2015–2019 (checkpoint selection, fold 8 of 9 expanding-window folds); calibration
2020–2021 (warning cutoffs); blind test 15 Mar 2022 – 19 Oct 2025 (1315 issues), opened once. Each period starts
73 days after the previous one ends (64 days of context + 9 lead days). Issues run from 15 March to 19 October,
the rainy season of the RMR. Normalization statistics use 1960–2014 only.

## The donor-day permutation (step 5)

For each of the 3872 issues of 2015–2025, one donor day is drawn (fixed seed 606) from another year, within ±15
days of the same calendar date. Three extra forecasts are made with the frozen network:

| Condition | Taken from the donor day |
|---|---|
| A | nothing (original forecast, read from step 4) |
| O | ocean: SST, latent and sensible heat flux over sea (fast and slow branches) + the 5 ORAS5 fields |
| T | atmosphere: the other 22 ERA5 channels everywhere + latent and sensible heat flux over land |
| OT | both |

Fixed fields and the calendar are never swapped. Two automatic checks guard the run: condition A recomputed for the
first issues equals the stored step-4 forecast, and swapping a day with itself leaves the forecast unchanged
(difference < 1e−5). Each output file holds, for the 9 RMR cells, the probabilities of 9 thresholds at 9 leads for
the 4 conditions, the observed rain, validity flags, cell weights, the donor date and the coastal ocean state of
the day before the issue.

A real donor day keeps the input inside the distribution the network was trained on (Hooker et al., 2021); it only
breaks the link with that day's rain. The two-player Shapley value then splits the skill fairly:
φ_ocean = ½[(G_A − G_O) + (G_T − G_OT)], with G the skill (reference score − score) of each condition.

## Paths that were not followed

Earlier exploratory runs neutralized or shifted the sea-surface temperature, removed ocean anomalies, or occluded
10° boxes. They were set aside because the perturbed inputs leave the training distribution; the donor-day
permutation replaced them. Their code is not part of this release.
