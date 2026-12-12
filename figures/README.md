# Figures of the paper

`python paper_figures.py [OUT_DIR]` draws Figs. 1–4 of the paper in Portuguese (`pt/`) and English (`en/`) from the
tables in `../results/` (PNG, 600 dpi, IEEE Access sizes: 85 or 177 mm wide). Fonts: Arial and Times New Roman,
read from `~/.fonts` or from the folder in `CF_FONTS`.

| Figure | Content | Tables |
|---|---|---|
| 1 | the ocean upstream of Recife: map, composites before ≥ 20 mm, ocean share | `composicao_chuva_forte.csv`, `parcela_oceano.csv` |
| 2 | architecture of the network (schematic) | — |
| 3 | skill by INMET band, most likely band vs observed, the 15 heaviest days | `acerto_faixas_inmet.csv`, `matriz_confusao_D1_teste.csv`, `casos_D0_D3.csv` |
| 4 | four versions of each forecast, GAM partition, ocean share by two methods | `quatro_versoes.csv`, `gam_particao_tres_partes.csv`, `parcela_oceano_completo.csv` |
