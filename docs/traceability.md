# Traceability: every number of the paper

Written by `analysis/check_paper_numbers.py` from the tables in `results/`. *Printed* is the value in the paper
(rounded as printed); *recomputed* comes from the file, whose SHA-256 (first 16 hex digits) identifies the exact
version used. The script that writes each file is listed in `analysis/README.md`.

| Claim | Printed | Recomputed | File | SHA-256 | Status |
|---|---|---|---|---|---|
| RPSS D+0, 2015-2025 (%) | 31.9 | 31.94 | `acerto_faixas_inmet.csv` | `88e47d14c28b4d67` | ok |
| RPSS D+1, 2015-2025 (%) | 10.9 | 10.89 | `acerto_faixas_inmet.csv` | `88e47d14c28b4d67` | ok |
| RPSS D+2, 2015-2025 (%) | 5.2 | 5.246 | `acerto_faixas_inmet.csv` | `88e47d14c28b4d67` | ok |
| RPSS D+3, 2015-2025 (%) | 4.1 | 4.074 | `acerto_faixas_inmet.csv` | `88e47d14c28b4d67` | ok |
| RPSS D+0, blind test (%) | 32.5 | 32.5 | `acerto_faixas_inmet.csv` | `88e47d14c28b4d67` | ok |
| RPSS D+1, blind test (%) | 11.3 | 11.34 | `acerto_faixas_inmet.csv` | `88e47d14c28b4d67` | ok |
| RPSS D+2, blind test (%) | 5.8 | 5.786 | `acerto_faixas_inmet.csv` | `88e47d14c28b4d67` | ok |
| RPSS D+3, blind test (%) | 4.9 | 4.937 | `acerto_faixas_inmet.csv` | `88e47d14c28b4d67` | ok |
| AUC 20-50 mm D+0, 2015-2025 | 0.964 | 0.9638 | `acerto_faixas_inmet.csv` | `88e47d14c28b4d67` | ok |
| AUC 20-50 mm D+1, 2015-2025 | 0.899 | 0.8987 | `acerto_faixas_inmet.csv` | `88e47d14c28b4d67` | ok |
| AUC 20-50 mm D+2, 2015-2025 | 0.859 | 0.8586 | `acerto_faixas_inmet.csv` | `88e47d14c28b4d67` | ok |
| AUC 20-50 mm D+3, 2015-2025 | 0.841 | 0.8407 | `acerto_faixas_inmet.csv` | `88e47d14c28b4d67` | ok |
| exact-band accuracy D+0, 2015-2025 (%) | 77.6 | 77.57 | `matriz_classes.csv` | `24254d260cd34c23` | ok |
| exact-band accuracy D+1, 2015-2025 (%) | 70.8 | 70.84 | `matriz_classes.csv` | `24254d260cd34c23` | ok |
| exact-band accuracy D+2, 2015-2025 (%) | 69.2 | 69.15 | `matriz_classes.csv` | `24254d260cd34c23` | ok |
| exact-band accuracy D+3, 2015-2025 (%) | 68.8 | 68.75 | `matriz_classes.csv` | `24254d260cd34c23` | ok |
| always 1-10 mm D+0, 2015-2025 (%) | 73.2 | 73.22 | `matriz_classes.csv` | `24254d260cd34c23` | ok |
| always 1-10 mm D+1, 2015-2025 (%) | 83.3 | 83.28 | `matriz_classes.csv` | `24254d260cd34c23` | ok |
| always 1-10 mm D+2, 2015-2025 (%) | 87.7 | 87.74 | `matriz_classes.csv` | `24254d260cd34c23` | ok |
| always 1-10 mm D+3, 2015-2025 (%) | 88.8 | 88.78 | `matriz_classes.csv` | `24254d260cd34c23` | ok |
| four versions: A D+0 (%) | 31.9 | 31.94 | `quatro_versoes.csv` | `6677776f5fe9787a` | ok |
| four versions: A D+1 (%) | 10.9 | 10.89 | `quatro_versoes.csv` | `6677776f5fe9787a` | ok |
| four versions: A D+2 (%) | 5.2 | 5.246 | `quatro_versoes.csv` | `6677776f5fe9787a` | ok |
| four versions: A D+3 (%) | 4.1 | 4.074 | `quatro_versoes.csv` | `6677776f5fe9787a` | ok |
| four versions: O D+0 (%) | 28.9 | 28.94 | `quatro_versoes.csv` | `6677776f5fe9787a` | ok |
| four versions: O D+1 (%) | 9.4 | 9.398 | `quatro_versoes.csv` | `6677776f5fe9787a` | ok |
| four versions: O D+2 (%) | 4.3 | 4.345 | `quatro_versoes.csv` | `6677776f5fe9787a` | ok |
| four versions: O D+3 (%) | 3.5 | 3.531 | `quatro_versoes.csv` | `6677776f5fe9787a` | ok |
| four versions: T D+0 (%) | -30 | -29.98 | `quatro_versoes.csv` | `6677776f5fe9787a` | ok |
| four versions: T D+1 (%) | -8.9 | -8.886 | `quatro_versoes.csv` | `6677776f5fe9787a` | ok |
| four versions: T D+2 (%) | -2.9 | -2.861 | `quatro_versoes.csv` | `6677776f5fe9787a` | ok |
| four versions: T D+3 (%) | -2.6 | -2.571 | `quatro_versoes.csv` | `6677776f5fe9787a` | ok |
| four versions: OT D+0 (%) | -31.3 | -31.26 | `quatro_versoes.csv` | `6677776f5fe9787a` | ok |
| four versions: OT D+1 (%) | -10.4 | -10.35 | `quatro_versoes.csv` | `6677776f5fe9787a` | ok |
| four versions: OT D+2 (%) | -3.7 | -3.67 | `quatro_versoes.csv` | `6677776f5fe9787a` | ok |
| four versions: OT D+3 (%) | -2.9 | -2.914 | `quatro_versoes.csv` | `6677776f5fe9787a` | ok |
| skill lost without the ocean, D1-3 (%) | 14.5 | 14.53 | `quatro_versoes.csv` | `6677776f5fe9787a` | ok |
| 95% CI low | 9 | 9.446 | `quatro_versoes.csv` | `6677776f5fe9787a` | ok |
| 95% CI high | 21 | 20.51 | `quatro_versoes.csv` | `6677776f5fe9787a` | ok |
| ocean share (Shapley) D+0, all bands (%) | 3 | 3.384 | `parcela_oceano_completo.csv` | `442b2723b57088f7` | ok |
| ocean share (Shapley) D+1, all bands (%) | 7 | 6.964 | `parcela_oceano_completo.csv` | `442b2723b57088f7` | ok |
| ocean share (Shapley) D+2, all bands (%) | 10 | 9.587 | `parcela_oceano_completo.csv` | `442b2723b57088f7` | ok |
| ocean share (Shapley) D+3, all bands (%) | 6 | 6.343 | `parcela_oceano_completo.csv` | `442b2723b57088f7` | ok |
| ocean share D1-3 (%) | 7 | 7.476 | `parcela_oceano_completo.csv` | `442b2723b57088f7` | ok |
| 95% CI low | 5 | 5.132 | `parcela_oceano_completo.csv` | `442b2723b57088f7` | ok |
| 95% CI high | 10 | 9.908 | `parcela_oceano_completo.csv` | `442b2723b57088f7` | ok |
| ocean share D1-3, blind test (%) | 6 | 6.115 | `parcela_oceano_completo.csv` | `442b2723b57088f7` | ok |
| ocean share 20-50 mm D+1 (%) | 25 | 25.33 | `parcela_oceano_completo.csv` | `442b2723b57088f7` | ok |
| 95% CI low | 17 | 16.78 | `parcela_oceano_completo.csv` | `442b2723b57088f7` | ok |
| 95% CI high | 34 | 34.43 | `parcela_oceano_completo.csv` | `442b2723b57088f7` | ok |
| ocean share 50-100 mm D+0 (%) | 24 | 24.36 | `parcela_oceano_completo.csv` | `442b2723b57088f7` | ok |
| paired PERMANOVA p D+0 | 0.0001 | 0.0001 | `permanova.csv` | `42371be78f937875` | ok |
| paired PERMANOVA p D+1 | 0.0001 | 0.0001 | `permanova.csv` | `42371be78f937875` | ok |
| paired PERMANOVA p D+2 | 0.0502 | 0.0502 | `permanova.csv` | `42371be78f937875` | ok |
| paired PERMANOVA p D+3 | 0.4101 | 0.4101 | `permanova.csv` | `42371be78f937875` | ok |
| PERMANOVA observed ocean pseudo-F D+0 | 26.9 | 26.95 | `permanova_oceano_costeiro.csv` | `f715f7788b19394c` | ok |
| PERMANOVA observed ocean pseudo-F D+1 | 15.3 | 15.34 | `permanova_oceano_costeiro.csv` | `f715f7788b19394c` | ok |
| PERMANOVA observed ocean pseudo-F D+2 | 12 | 12.04 | `permanova_oceano_costeiro.csv` | `f715f7788b19394c` | ok |
| PERMANOVA observed ocean pseudo-F D+3 | 11.4 | 11.44 | `permanova_oceano_costeiro.csv` | `f715f7788b19394c` | ok |
| PERMANOVA observed ocean, largest p | 0.0002 | 0.0002 | `permanova_oceano_costeiro.csv` | `f715f7788b19394c` | ok |
| PERMANOVA observed ocean n | 14520 | 1.452e+04 | `permanova_oceano_costeiro.csv` | `f715f7788b19394c` | ok |
| GAM ocean-only part D+0 (%) | 3.6 | 3.633 | `gam_particao_tres_partes.csv` | `04413af0d5790d7d` | ok |
| GAM ocean-only part D+1 (%) | 9.8 | 9.813 | `gam_particao_tres_partes.csv` | `04413af0d5790d7d` | ok |
| GAM ocean-only part D+2 (%) | 13.5 | 13.53 | `gam_particao_tres_partes.csv` | `04413af0d5790d7d` | ok |
| GAM ocean-only part D+3 (%) | 19.1 | 19.06 | `gam_particao_tres_partes.csv` | `04413af0d5790d7d` | ok |
| GAM ocean total D+0 (%) | 7.5 | 7.516 | `gam_particao_tres_partes.csv` | `04413af0d5790d7d` | ok |
| GAM ocean total D+1 (%) | 15.7 | 15.68 | `gam_particao_tres_partes.csv` | `04413af0d5790d7d` | ok |
| GAM ocean total D+2 (%) | 20.5 | 20.46 | `gam_particao_tres_partes.csv` | `04413af0d5790d7d` | ok |
| GAM ocean total D+3 (%) | 24.1 | 24.11 | `gam_particao_tres_partes.csv` | `04413af0d5790d7d` | ok |
| heavy cases: median highest P(>=20 mm) D+0 (%) | 52 | 52.33 | `casos_D0_D3.csv` | `72f93c8a66ebdcb9` | ok |
| heavy cases: median highest P(>=20 mm) D+1 (%) | 8.8 | 8.771 | `casos_D0_D3.csv` | `72f93c8a66ebdcb9` | ok |
| heavy cases: median highest P(>=20 mm) D+2 (%) | 5 | 5.144 | `casos_D0_D3.csv` | `72f93c8a66ebdcb9` | ok |
| heavy cases: median highest P(>=20 mm) D+3 (%) | 5 | 5.201 | `casos_D0_D3.csv` | `72f93c8a66ebdcb9` | ok |
| blind test RPS network D+0 | 0.0332 | 0.03319 | `teste_cego_por_antecedencia.csv` | `2f8deb2b1e2a4303` | ok |
| blind test RPS network D+1 | 0.0436 | 0.04363 | `teste_cego_por_antecedencia.csv` | `2f8deb2b1e2a4303` | ok |
| blind test RPS network D+2 | 0.0464 | 0.04638 | `teste_cego_por_antecedencia.csv` | `2f8deb2b1e2a4303` | ok |
| blind test RPS network D+3 | 0.0468 | 0.04684 | `teste_cego_por_antecedencia.csv` | `2f8deb2b1e2a4303` | ok |
| blind test RPS network D+4 | 0.0474 | 0.04739 | `teste_cego_por_antecedencia.csv` | `2f8deb2b1e2a4303` | ok |
| blind test RPS network D+5 | 0.0479 | 0.04791 | `teste_cego_por_antecedencia.csv` | `2f8deb2b1e2a4303` | ok |
| blind test RPS network D+6 | 0.0482 | 0.04819 | `teste_cego_por_antecedencia.csv` | `2f8deb2b1e2a4303` | ok |
| blind test RPS network D+7 | 0.0485 | 0.04846 | `teste_cego_por_antecedencia.csv` | `2f8deb2b1e2a4303` | ok |
| blind test RPS network D+8 | 0.0483 | 0.04833 | `teste_cego_por_antecedencia.csv` | `2f8deb2b1e2a4303` | ok |
| blind test RPS persistence D+0 | 0.0755 | 0.07548 | `teste_cego_por_antecedencia.csv` | `2f8deb2b1e2a4303` | ok |
| blind test RPS persistence D+1 | 0.0892 | 0.08919 | `teste_cego_por_antecedencia.csv` | `2f8deb2b1e2a4303` | ok |
| blind test RPS persistence D+2 | 0.0916 | 0.0916 | `teste_cego_por_antecedencia.csv` | `2f8deb2b1e2a4303` | ok |
| blind test RPS persistence D+3 | 0.0901 | 0.09006 | `teste_cego_por_antecedencia.csv` | `2f8deb2b1e2a4303` | ok |
| blind test RPS persistence D+4 | 0.0926 | 0.09258 | `teste_cego_por_antecedencia.csv` | `2f8deb2b1e2a4303` | ok |
| blind test RPS persistence D+5 | 0.0936 | 0.09362 | `teste_cego_por_antecedencia.csv` | `2f8deb2b1e2a4303` | ok |
| blind test RPS persistence D+6 | 0.0963 | 0.09629 | `teste_cego_por_antecedencia.csv` | `2f8deb2b1e2a4303` | ok |
| blind test RPS persistence D+7 | 0.0943 | 0.09431 | `teste_cego_por_antecedencia.csv` | `2f8deb2b1e2a4303` | ok |
| blind test RPS persistence D+8 | 0.0978 | 0.09784 | `teste_cego_por_antecedencia.csv` | `2f8deb2b1e2a4303` | ok |
