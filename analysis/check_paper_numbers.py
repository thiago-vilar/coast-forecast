"""Recompute every number quoted in the paper from the tables in results/ and compare with the printed value.

Writes results/paper_numbers.csv (claim, printed value, recomputed value, source file, SHA-256 of the file, status)
and exits with status 1 if any claim falls outside its rounding tolerance.
Usage: python check_paper_numbers.py [--results ../results]
"""
import argparse, hashlib, sys
from pathlib import Path
import numpy as np, pandas as pd


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def claims(R):
    rd = lambda f: pd.read_csv(R / f)
    a = rd("acerto_faixas_inmet.csv"); a["lead"] = a["lead"].astype(str)
    ab = lambda per, med, lead, cls: a[(a.periodo == per) & (a.medida == med) & (a.lead == str(lead)) & (a.classe == cls)].valor.iloc[0]
    m = rd("matriz_classes.csv"); mc = lambda per, lead, col: m[(m.periodo == per) & (m.lead == lead)][col].iloc[0]
    q = rd("quatro_versoes.csv").set_index("lead")
    p = rd("parcela_oceano_completo.csv"); p["lead"] = p["lead"].astype(str)
    ps = lambda per, faixa, lead, col="parcela": p[(p.periodo == per) & (p.faixa == faixa) & (p.lead == str(lead))][col].iloc[0]
    pm = rd("permanova.csv")
    po = rd("permanova_oceano_costeiro.csv")
    g3 = rd("gam_particao_tres_partes.csv").set_index("lead")
    c = rd("casos_D0_D3.csv"); cm = lambda l: 100 * c[c.lead == l].pmaxA_20.median()
    t = rd("teste_cego_por_antecedencia.csv")
    tc = lambda prev, lead, col: t[(t.area == "rmr") & (t.previsao == prev) & (t.lead == f"D+{lead}")][col].iloc[0]
    out = []
    def add(claim, printed, value, f, tol):
        out.append(dict(claim=claim, printed=printed, recomputed=float(value), file=f, tol=tol))
    for l, v in zip(range(4), (31.9, 10.9, 5.2, 4.1)):
        add(f"RPSS D+{l}, 2015-2025 (%)", v, 100 * ab("2015-2025", "RPSS", l, "todas"), "acerto_faixas_inmet.csv", 0.05)
    for l, v in zip(range(4), (32.5, 11.3, 5.8, 4.9)):
        add(f"RPSS D+{l}, blind test (%)", v, 100 * ab("teste 2022-2025", "RPSS", l, "todas"), "acerto_faixas_inmet.csv", 0.05)
    for l, v in zip(range(4), (0.964, 0.899, 0.859, 0.841)):
        add(f"AUC 20-50 mm D+{l}, 2015-2025", v, ab("2015-2025", "AUC", l, "20–50"), "acerto_faixas_inmet.csv", 0.0005)
    for l, v in zip(range(4), (77.6, 70.8, 69.2, 68.8)):
        add(f"exact-band accuracy D+{l}, 2015-2025 (%)", v, 100 * mc("2015-2025", l, "acerto"), "matriz_classes.csv", 0.05)
    for l, v in zip(range(4), (73.2, 83.3, 87.7, 88.8)):
        add(f"always 1-10 mm D+{l}, 2015-2025 (%)", v, 100 * mc("2015-2025", l, "acerto_resposta_fixa_1a10"), "matriz_classes.csv", 0.05)
    for lead, v in (("D+0", 31.9), ("D+1", 10.9), ("D+2", 5.2), ("D+3", 4.1)):
        add(f"four versions: A {lead} (%)", v, q.loc[lead, "A"], "quatro_versoes.csv", 0.05)
    for lead, v in (("D+0", 28.9), ("D+1", 9.4), ("D+2", 4.3), ("D+3", 3.5)):
        add(f"four versions: O {lead} (%)", v, q.loc[lead, "O"], "quatro_versoes.csv", 0.05)
    for lead, v in (("D+0", -30.0), ("D+1", -8.9), ("D+2", -2.9), ("D+3", -2.6)):
        add(f"four versions: T {lead} (%)", v, q.loc[lead, "T"], "quatro_versoes.csv", 0.05)
    for lead, v in (("D+0", -31.3), ("D+1", -10.4), ("D+2", -3.7), ("D+3", -2.9)):
        add(f"four versions: OT {lead} (%)", v, q.loc[lead, "OT"], "quatro_versoes.csv", 0.05)
    add("skill lost without the ocean, D1-3 (%)", 14.5, q.loc["D1-3", "perda_oceano"], "quatro_versoes.csv", 0.05)
    add("  95% CI low", 9, q.loc["D1-3", "lo"], "quatro_versoes.csv", 0.5)
    add("  95% CI high", 21, q.loc["D1-3", "hi"], "quatro_versoes.csv", 0.5)
    for l, v in zip(range(4), (3, 7, 10, 6)):
        add(f"ocean share (Shapley) D+{l}, all bands (%)", v, ps("2015-2025", "todas", l), "parcela_oceano_completo.csv", 0.5)
    add("ocean share D1-3 (%)", 7, ps("2015-2025", "todas", "D1-3"), "parcela_oceano_completo.csv", 0.5)
    add("  95% CI low", 5, ps("2015-2025", "todas", "D1-3", "IC025"), "parcela_oceano_completo.csv", 0.5)
    add("  95% CI high", 10, ps("2015-2025", "todas", "D1-3", "IC975"), "parcela_oceano_completo.csv", 0.5)
    add("ocean share D1-3, blind test (%)", 6, ps("teste", "todas", "D1-3"), "parcela_oceano_completo.csv", 0.5)
    add("ocean share 20-50 mm D+1 (%)", 25, ps("2015-2025", "20–50", 1), "parcela_oceano_completo.csv", 0.5)
    add("  95% CI low", 17, ps("2015-2025", "20–50", 1, "IC025"), "parcela_oceano_completo.csv", 0.5)
    add("  95% CI high", 34, ps("2015-2025", "20–50", 1, "IC975"), "parcela_oceano_completo.csv", 0.5)
    add("ocean share 50-100 mm D+0 (%)", 24, ps("2015-2025", "50–100", 0), "parcela_oceano_completo.csv", 0.5)
    for l, v in zip(range(4), (0.0001, 0.0001, 0.0502, 0.4101)):
        add(f"paired PERMANOVA p D+{l}", v, pm.p_num.iloc[l], "permanova.csv", 0.00005)
    for l, v in zip(range(4), (26.9, 15.3, 12.0, 11.4)):
        add(f"PERMANOVA observed ocean pseudo-F D+{l}", v, po.pseudoF.iloc[l], "permanova_oceano_costeiro.csv", 0.05)
    add("PERMANOVA observed ocean, largest p", 0.0002, po.p.max(), "permanova_oceano_costeiro.csv", 0.0001)
    add("PERMANOVA observed ocean n", 14520, po.n.iloc[0], "permanova_oceano_costeiro.csv", 0)
    for l, v in zip(range(4), (3.6, 9.8, 13.5, 19.1)):
        add(f"GAM ocean-only part D+{l} (%)", v, g3.loc[f"D+{l}", "so_oceano"], "gam_particao_tres_partes.csv", 0.05)
    for l, v in zip(range(4), (7.5, 15.7, 20.5, 24.1)):
        add(f"GAM ocean total D+{l} (%)", v, g3.loc[f"D+{l}", "oceano_total"], "gam_particao_tres_partes.csv", 0.05)
    for l, v in zip(range(4), (52, 8.8, 5, 5)):
        add(f"heavy cases: median highest P(>=20 mm) D+{l} (%)", v, cm(l), "casos_D0_D3.csv", 0.5 if l != 1 else 0.05)
    for l, v in zip(range(9), (0.0332, 0.0436, 0.0464, 0.0468, 0.0474, 0.0479, 0.0482, 0.0485, 0.0483)):
        add(f"blind test RPS network D+{l}", v, tc("model", l, "rps"), "teste_cego_por_antecedencia.csv", 0.00005)
    for l, v in zip(range(9), (0.0755, 0.0892, 0.0916, 0.0901, 0.0926, 0.0936, 0.0963, 0.0943, 0.0978)):
        add(f"blind test RPS persistence D+{l}", v, tc("persistence", l, "rps"), "teste_cego_por_antecedencia.csv", 0.00005)
    return out


def main(a):
    R = a.results; rows = claims(R)
    T = pd.DataFrame(rows)
    T["status"] = np.where((T.recomputed - T.printed).abs() <= T.tol + 1e-12, "ok", "DIFFERS")
    T["sha256"] = [sha(R / f)[:16] for f in T.file]
    T.to_csv(R / "paper_numbers.csv", index=False)
    if a.docs:
        linhas = ["# Traceability: every number of the paper", "",
                  "Written by `analysis/check_paper_numbers.py` from the tables in `results/`. *Printed* is the value in the paper",
                  "(rounded as printed); *recomputed* comes from the file, whose SHA-256 (first 16 hex digits) identifies the exact",
                  "version used. The script that writes each file is listed in `analysis/README.md`.", "",
                  "| Claim | Printed | Recomputed | File | SHA-256 | Status |", "|---|---|---|---|---|---|"]
        for r in T.itertuples():
            linhas.append(f"| {r.claim.strip()} | {r.printed:g} | {r.recomputed:.4g} | `{r.file}` | `{r.sha256}` | {r.status} |")
        a.docs.write_text("\n".join(linhas) + "\n", encoding="utf-8")
    bad = T[T.status != "ok"]
    print(f"{len(T)} numbers checked, {len(bad)} differ")
    if len(bad): print(bad.to_string(index=False))
    sys.exit(1 if len(bad) else 0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path(__file__).resolve().parent.parent / "results")
    p.add_argument("--docs", type=Path, default=None, help="also write this Markdown table (docs/traceability.md)")
    main(p.parse_args())
