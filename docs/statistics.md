# Statistics

All scripts are in `analysis/`; shared routines in `analysis/common.py`.

| Quantity | Definition | Script |
|---|---|---|
| CRPS (mm) | continuous ranked probability score of the full predictive distribution; checkpoint selection | `network/oceanatmo/metrics.py` |
| RPS / RPSS | ranked probability score over the 5 band boundaries (1, 10, 20, 50, 100 mm); RPSS = 1 − RPS / RPS_climatology | `a01`, `a02`, `a08` |
| Brier / BSS | Brier score of each of the six exclusive INMET bands; BSS against climatology | `a01` |
| AUC | rank area under the ROC curve of each band's probability, cell-days | `a01` |
| Reliability, FSS | reliability diagrams (10 bins) and fractions skill score on the coastal grid, blind test | `a08` |
| Exact-band accuracy, HSS | most likely band vs observed band, weighted cell-days (≥ 50 mm merged) | `a01` |
| Climatology | per cell and day of year, 1960–2014, ±15-day window | `common.climatologia` |
| Persistence | the rain of the last observed day (D−1), censored below 1 mm, as a deterministic forecast for every lead | `network/oceanatmo/verification.py` |
| Block bootstrap | 1000 resamples of blocks of up to 30 consecutive issue days; 95 % percentile intervals; two-sided bootstrap p | `common.blocos` |
| Ocean share | two-player Shapley split of the skill of A between ocean and atmosphere, by band and lead | `a02`, `a04` |
| Skill lost without the ocean | 100 (G_A − G_O) / G_A | `a03` |
| Multiple testing | Benjamini–Hochberg q over the bands × leads of each period | `common.bh` |
| Paired PERMANOVA | band-probability vectors with vs without the ocean of the day, same dates; 9999 sign flips by block | `common.permanova_pareada` |
| PERMANOVA of the observed ocean | 6 standardized ocean variables (evaporation and SST in 3 boxes) on day d−lag vs the band observed on day d; Euclidean distance; labels permuted within calendar month in one-month blocks; 9999 permutations; 1960–2025, n = 14 520 | `a06` |
| Composites | standardized evaporation, SST and water vapour in the 7 days before the 445 days ≥ 20 mm; bootstrap of whole years | `a06` |
| GAM | logistic model with penalized cubic splines (scikit-learn `SplineTransformer` + L2 `LogisticRegression`, C = 0.03) for ≥ 20 mm 1–4 days ahead, 1979–2025, leave-5-years-out; ocean group = sst, slhf and the 5 ORAS5 fields; gain split into ocean-only, shared and atmosphere-only parts; bootstrap of whole years | `a07` |

Seeds are fixed in every script, so a rerun reproduces the tables exactly.
