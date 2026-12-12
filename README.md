# coast-forecast

Code, configuration and result tables behind the paper

> T. C. Vilar and D. R. A. Veleda, "Coastal Rainfall Forecasting With Deep Learning and Satellite-Based Atmosphere
> and Ocean Reanalysis Data: How Much Comes From the Ocean in Recife, Brazil", submitted to *IEEE Access* (2026).

A hybrid ConvLSTM network forecasts daily rainfall over the coast of Northeast Brazil (output grid 2–12°S, 40–34°W,
verified on the 9 cells of the Recife Metropolitan Region, RMR) from 0 to 8 days ahead, as a probability
distribution. Inputs are 25 daily ERA5 channels, 5 monthly ORAS5 ocean fields and fixed fields over the tropical
Atlantic (30°S–30°N, 100°W–20°E, 0.25°). A donor-day permutation with a two-player Shapley split then measures
how much of the forecast skill comes from the ocean.

| Result (2015–2025, 3872 issues) | Value | Table |
|---|---|---|
| RPSS over climatology, D+0 / D+1 / D+2 / D+3 | 31.9 / 10.9 / 5.2 / 4.1 % | `results/acerto_faixas_inmet.csv` |
| Skill lost without the ocean of the day, D+1–3 | 14.5 % (95 % CI 9–21 %) | `results/quatro_versoes.csv` |
| Ocean share of the skill (Shapley), D+1–3 | 7 % (5–10 %) | `results/parcela_oceano_completo.csv` |
| Ocean share for 20–50 mm, D+1 | 25 % (17–34 %) | `results/parcela_oceano_completo.csv` |

Every number quoted in the paper is recomputed from `results/` by `analysis/check_paper_numbers.py`; the list,
with the source file and its SHA-256, is in [`docs/traceability.md`](docs/traceability.md).

## Repository map

| Folder | Content |
|---|---|
| [`network/`](network) | the network: model, data loader, losses, metrics, training, evaluation, inference, tests (package `oceanatmo`), and the small frozen artifacts (masks, invariants, normalization statistics of fold 8) |
| [`experiments/training/`](experiments/training) | exact configuration of experiment 06 and its training logs |
| [`experiments/full_grid_inference/`](experiments/full_grid_inference) | forecasts of the frozen network on the full output grid, 2015–2025 (GPU) |
| [`experiments/permutation/`](experiments/permutation) | donor-day permutation: ocean, atmosphere or both taken from another year (GPU) |
| [`data_preparation/`](data_preparation) | extraction of the ERA5 box series, the daily target rain and the ORAS5 monthly fields used by the statistics |
| [`analysis/`](analysis) | all statistics of the paper (CPU): skill by INMET band, Shapley share, block bootstrap, PERMANOVA, GAM |
| [`results/`](results) | the tables behind every figure and number of the paper |
| [`figures/`](figures) | the script that draws the four figures of the paper (Portuguese and English) |
| [`docs/`](docs) | data sources, architecture, experiments, statistics, traceability |

## Three ways to reproduce

1. **Check the paper's numbers** (seconds, no data): `python analysis/check_paper_numbers.py`
2. **Recompute every table** (1–2 h on a laptop CPU): download the data record from Zenodo
   ([doi:10.5281/zenodo.25135639](https://doi.org/10.5281/zenodo.25135639)), then `bash analysis/run_all.sh /path/to/data`
3. **Run the network** (GPU, ERA5/ORAS5 Zarr stores): see [`docs/reproduce.md`](docs/reproduce.md). Training took
   299 h on one RTX 3090; the permutation took about 11 h.

## Installation

```bash
conda env create -f environment.yml && conda activate coast-forecast
pip install -e network            # the network package (oceanatmo)
pytest network/tests tests        # 90+ CPU tests on synthetic data, plus the privacy check of the repository
```

## Data

No reanalysis data are redistributed here. ERA5 (Hersbach et al., 2020) and ORAS5 (Zuo et al., 2019) are
available from the Copernicus Climate Data Store; [`docs/data.md`](docs/data.md) lists every variable, level, domain
and period. The trained weights (`best_val_crps.pt`, 982 MB), the permutation outputs and the derived series used by
the statistics are in the Zenodo data record [doi:10.5281/zenodo.25135639](https://doi.org/10.5281/zenodo.25135639).

## License

Code: MIT (`LICENSE`). Tables, figures and documentation: CC BY 4.0 (`LICENSE-data`). Contains modified Copernicus
Climate Change Service information (2026); neither the European Commission nor ECMWF is responsible for any use
of it.

## Author

Thiago Cabral Vilar, Department of Oceanography, Federal University of Pernambuco (UFPE), Recife, Brazil.
ORCID [0009-0005-6181-5961](https://orcid.org/0009-0005-6181-5961).
