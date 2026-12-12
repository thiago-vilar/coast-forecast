# Result tables

Every table here is written by a script in `../analysis/` from the Zenodo data record; column names keep the
Portuguese of the original analysis. `paper_numbers.csv` lists each number quoted in the paper next to its
recomputed value, source file and SHA-256 (see `../docs/traceability.md`).

Common columns: `periodo` (2015-2025 = all 3872 issues; teste = blind test 15 Mar 2022 – 19 Oct 2025, 1315 issues),
`lead` (days ahead, 0–8), `faixa`/`classe` (INMET band: <1, 1–10, 10–20, 20–50, 50–100, ≥100 mm; `todas` = all bands
through the RPS), `valor`/`parcela` (estimate), `IC025`/`IC975` (95 % block-bootstrap interval), `p` (two-sided
bootstrap p), `q` (Benjamini–Hochberg), `valida` (the network has skill there, so a share is meaningful).

| File | Content |
|---|---|
| `acerto_faixas_inmet.csv` | RPSS, BSS and AUC by band and lead |
| `matriz_classes.csv` | exact-band accuracy, fixed 1–10 mm answer, HSS |
| `matriz_confusao_D1_teste.csv` | most likely band at D+1 vs observed band, blind test, % of each row |
| `quatro_versoes.csv` | RPSS of A, O, T, OT and skill lost without the ocean (`perda_oceano`) |
| `parcela_oceano_completo.csv`, `parcela_oceano.csv` | ocean share (Shapley) by period, band and lead |
| `parcela_oceano_D0_D8.csv` | the same and the network's skill (`acerto`) at every lead to D+8 |
| `permanova.csv`, `permanova_pareada_D0_D8.csv` | paired PERMANOVA, forecasts with vs without the ocean of the day |
| `permanova_oceano_costeiro.csv` | PERMANOVA of the observed upstream ocean vs the band observed 1–4 days later |
| `composicao_chuva_forte.csv` | standardized ocean and vapour anomalies in the 7 days before ≥ 20 mm |
| `casos_D0_D3.csv` | forecast probabilities for the 15 days with ≥ 50 mm |
| `gam_rede_bootstrap.csv`, `gam_parcela_oceano.csv`, `gam_particao_tres_partes.csv` | additive model: skill, losses per variable, ocean share, three-part partition |
| `teste_cego_por_antecedencia.csv`, `teste_cego_confiabilidade.csv`, `teste_cego_fss.csv` | blind test: scores by lead, reliability, FSS |
