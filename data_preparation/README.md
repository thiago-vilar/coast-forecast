# Inputs of the statistics, extracted from the Zarr stores

| Script | Output | Used by |
|---|---|---|
| `01_extract_era5_series.py --data-root DATA --out DIR --anos 1959 2025` | per year: `series_<y>.npz` (17 ERA5 variables × 4 boxes), `tp_alvo_<y>.npy` (daily rain, 41 × 25) | a05–a07 |
| `02_extract_oras5_sst_heat.py --data-root DATA --out DIR/oras5_mensal_0p5.npz --anos 1959 2025` | ORAS5 SST and heat content, monthly, 0.5° | a07 |
| `OAF_DATA_ROOT=DATA python 03_extract_oras5_sal_mld_ssh.py DIR` | ORAS5 salinity, mixed-layer depth, sea level, 1978–2025, 0.5° | a07 |
| `04_pack_series.py DIR` | `series_caixas_1959_2025.npz`, `tp_alvo_1959_2025.npz` | a01–a07 |

They read the stores with the network's own reader (`network/oceanatmo/zarr_reader.py`). The outputs are in the
Zenodo data record, so this step is only needed to rebuild them from ERA5/ORAS5.
