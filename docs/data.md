# Data

Nothing in this file is redistributed by the repository except where marked. ERA5 and ORAS5 are Copernicus products
(licence: Copernicus/ECMWF, attribution required). Derived files are in the Zenodo data record (CC BY 4.0).

## Inputs of the network (Zarr v3 stores, one per year)

| Source | Variables | Levels | Time step | Period used |
|---|---|---|---|---|
| ERA5 reanalysis (Hersbach et al., 2020), CDS "reanalysis-era5-single-levels" | `cape msl slhf sshf sst t2m tcwv tp u10 v10` | surface | daily | 1959–2025 |
| ERA5, CDS "reanalysis-era5-pressure-levels" | `q u v w z` | 850, 500, 200 hPa | daily | 1959–2025 |
| ORAS5 ocean reanalysis (Zuo et al., 2019), CDS "reanalysis-oras5" | `sohtc300 somxl010 sosaline sossheig sosstsst` | surface / 0–300 m | monthly | 1958–2025 |
| ERA5 invariants | land–sea mask, orography | — | fixed | — |

* Domain: 30°S–30°N, 100°W–20°E on a regular 0.25° grid, 241 × 481 cells (row 0 = 30°N). ORAS5 was regridded
  to the same grid before writing the stores.
* Stores: `ERA5_Zarr_<year>.zarr` (all ERA5 variables of that year, pressure levels in the order 850, 500, 200)
  and `ORAS5_Zarr_<year>.zarr` (12 months), read by `network/oceanatmo/zarr_reader.py` with numpy + numcodecs only.
  `network/artifacts/inventory/inventory.json` records every store, variable, shape and the SHA-256 of each
  metadata file (`INVENTORY_ID` in the checkpoint). Its `data_root_runtime` field was replaced by `<data_zarr>`
  in this release; that field is excluded from the ID.
* Target: ERA5 `tp`, converted from m to mm/day, on the 41 × 25 output grid (2–12°S, 40–34°W). Daily totals follow
  local time (UTC−3). Rain below 1 mm is set to zero in the censored target only.
* Causality: the network sees days D−64 … D−1 of ERA5 and only ORAS5 months that ended before D; the data loader
  asserts both rules (`network/oceanatmo/data_loader.py`).
* The scripts that downloaded ERA5/ORAS5 from the CDS and wrote the Zarr stores were run once in a separate
  workspace and are not part of this release; the stores' layout above and the inventory are what the code checks.

## Frozen artifacts in the repository (`network/artifacts/`)

| File | Content | ID checked at load |
|---|---|---|
| `invariants/lsm.npy`, `orography.npy`, `rmr.geojson` | ERA5 land–sea mask and orography on the context grid; official RMR polygon | `INVARIANTS_ID`, `RMR_ID` |
| `masks/*.npz` | land fraction, ocean input mask, regional and RMR evaluation weights (9 cells) | `LANDMASK_ID`, `OCEANMASK_ID`, `REGIONAL_ID` |
| `stats/norm_stats_fold8.npz` | per-channel, per-month normalization fitted on 1960–2014 only | `STATS_ID` |
| `inventory/inventory.json` | inventory of the Zarr stores | `INVENTORY_ID` |

## Derived files used by the statistics (Zenodo data record)

| File | Content | Made by |
|---|---|---|
| `tp_alvo_1959_2025.npz` | `tp` [24472 days, 41, 25] daily ERA5 rain (mm) on the output grid, `dates` | `data_preparation/01_*`, `04_*` |
| `series_caixas_1959_2025.npz` | daily cos-latitude-weighted means of 17 ERA5 variables in 4 boxes, keys `<var>|<box>` | `data_preparation/01_*`, `04_*` |
| `oras5_mensal_0p5.npz` | ORAS5 `sosstsst`, `sohtc300`, monthly 1959–2025, 0.5° | `data_preparation/02_*` |
| `oras5_sal_mld_0p5.npz` | ORAS5 `sosaline`, `somxl010`, `sossheig`, monthly 1978–2025, 0.5° | `data_preparation/03_*` |
| `permutation_run/` | 3872 files `emissoes/YYYY-MM-DD.npz` + `plano.json` (see docs/experiments.md) | `experiments/permutation` |
| `experiment06_blindtest_2022_2025.json` | official blind-test evaluation | `network/evaluate.py` |
| `experimento06_validation_*.json`, `experimento06_calibration_2020_2021.json` | validation and calibration evaluations | `network/evaluate.py` |
| `best_val_crps.pt` | checkpoint of experiment 06 (epoch 21), with EMA weights | `network/train.py` |

Boxes (N, S, W, E): `rmr_env` (−7, −9, −35.5, −34.5) RMR and its coast; `costa_ne` (−5, −10, −36, −34.5) eastern
coastal strip; `oceano_1d` (−6, −10, −34, −30) ocean about one day upstream; `oceano_3d` (−5, −12, −30, −20)
ocean two to three days upstream.

INMET daily warning bands used throughout: < 1, 1–10, 10–20, 20–50, 50–100 and ≥ 100 mm.
