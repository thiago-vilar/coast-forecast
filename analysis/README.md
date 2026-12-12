# Statistics of the paper (CPU)

`bash run_all.sh DATA_DIR [OUT_DIR]` runs everything in order and then `check_paper_numbers.py`. Each script also
runs alone: `python aNN_*.py --data DATA_DIR [--out OUT_DIR]` (default output: `../results`).

| Script | Paper item | Output in `results/` | Time |
|---|---|---|---|
| `a01_skill_by_band.py` | Fig. 3a–b; RPSS, BSS, AUC by INMET band; exact-band accuracy | `acerto_faixas_inmet.csv`, `matriz_classes.csv`, `matriz_confusao_D1_teste.csv` | 1 min |
| `a02_ocean_share.py` | Fig. 4c; ocean share (Shapley) by band and lead; paired PERMANOVA | `parcela_oceano_completo.csv`, `parcela_oceano.csv`, `permanova.csv` | 1 min |
| `a03_four_versions.py` | Fig. 4a; RPSS of A, O, T, OT; skill lost without the ocean | `quatro_versoes.csv` | 1 min |
| `a04_medium_range.py` | D+4 to D+8 | `parcela_oceano_D0_D8.csv`, `permanova_pareada_D0_D8.csv` | 2 min |
| `a05_heavy_cases.py` | Fig. 3c; the 15 days with ≥ 50 mm | `casos_D0_D3.csv` | seconds |
| `a06_permanova_composites.py` | Fig. 1b; PERMANOVA of the observed ocean; composites before ≥ 20 mm | `permanova_oceano_costeiro.csv`, `composicao_chuva_forte.csv` | 1 min |
| `a07_gam.py` | Fig. 4b; GAM with the network's inputs; three-part partition | `gam_*.csv`, `gam_rede_previsoes_cv.pkl` | 30–60 min |
| `a08_blind_test_tables.py` | RPS/CRPS by lead vs persistence and climatology; reliability; FSS | `teste_cego_*.csv` | seconds |
| `check_paper_numbers.py` | every number quoted in the text | `paper_numbers.csv` | seconds |

`common.py` holds the routines shared by all scripts (loading, climatology, scores, Shapley, block bootstrap,
PERMANOVA, Benjamini–Hochberg). Methods: `../docs/statistics.md`.
