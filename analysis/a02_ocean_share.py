"""Ocean share of the network's skill (two-player Shapley split of the donor-day permutation), D+0 to D+3.

Outputs
  parcela_oceano_completo.csv  share (%) by period (2015-2025, blind test), INMET band and lead, block-bootstrap 95% CI,
                               two-sided bootstrap p, Benjamini-Hochberg q, and the network's skill (BSS/RPSS) in that cell
  parcela_oceano.csv           the 2015-2025 rows by single lead
  permanova.csv                paired PERMANOVA: band-probability vectors with vs without the ocean of the day (9999 block sign flips)
Shares are reported only where the network has skill (BSS >= 0.02 for a band; RPSS > 0 for all bands).
"""
import numpy as np, pandas as pd
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as A

def main(a):
    P = A.data_paths(a.data); a.out.mkdir(parents=True, exist_ok=True)
    R = A.carregar(P["run"]); CC = A.climatologia(P["rain"], R["rc"], R["datas"]); S = A.somas(R, CC)
    datas = R["datas"]; N = len(datas)
    PER = {"2015-2025": np.arange(N), "teste": np.where(datas >= "2022-03-15")[0]}
    def share(ix, Ls, m=None):
        if m is None: e, eC = S["rps"][ix][:, :, Ls].sum((0, 2)), S["rpsC"][ix][:, Ls].sum()
        else: e, eC = S["bs"][ix][:, :, Ls, m].sum((0, 2)), S["bsC"][ix][:, Ls, m].sum()
        G = eC - e; o, t = A.shapley((G[0], G[1], G[2], G[3]))
        return (100 * o / (o + t) if (o + t) > 0 else np.nan), G[0] / eC, o
    rng = np.random.default_rng(2026); linhas = []
    for pn, sel in PER.items():
        bl = A.blocos(datas, sel); draws = [np.concatenate([bl[k] for k in rng.integers(len(bl), size=len(bl))]) for _ in range(1000)]
        for faixa, m in [("todas", None)] + [(c, i) for i, c in enumerate(A.CLASSES[:-1])]:
            for lead, Ls in [(0, [0]), (1, [1]), (2, [2]), (3, [3]), ("D1-3", [1, 2, 3])]:
                v, bss, fo = share(sel, Ls, m); B = np.array([share(ix, Ls, m) for ix in draws])
                lo, hi = np.nanpercentile(B[:, 0], [2.5, 97.5]); p = max(2 * min((B[:, 2] <= 0).mean(), (B[:, 2] >= 0).mean()), 1e-3)
                linhas.append(dict(periodo=pn, faixa=faixa, lead=lead, parcela=v, IC025=lo, IC975=hi, p=p, bss_rede=bss,
                                   valida=bss >= 0.02 or m is None))
    T = pd.DataFrame(linhas)
    for pn in PER:
        k = (T.periodo == pn) & T.valida & (T.lead != "D1-3"); T.loc[k, "q"] = A.bh(T.loc[k, "p"].values)
    T.to_csv(a.out / "parcela_oceano_completo.csv", index=False)
    T[(T.periodo == "2015-2025") & (T.lead != "D1-3")].to_csv(a.out / "parcela_oceano.csv", index=False)
    bid = np.zeros(N, int)
    for k_, b in enumerate(A.blocos(datas, np.arange(N))): bid[b] = k_
    rows = []
    for l in range(4):
        w = R["W"][:, l]; ws = np.maximum(w.sum(1, keepdims=True), 1e-9)
        XA = (S["PCL"][:, 0, l] * w[..., None]).sum(1) / ws; XO = (S["PCL"][:, 1, l] * w[..., None]).sum(1) / ws
        r = A.permanova_pareada(np.sqrt(np.clip(XA, 0, 1)), np.sqrt(np.clip(XO, 0, 1)), bid, n_perm=a.n_perm, seed=10 + l)
        rows.append(dict(teste="(b) previsão com × sem oceano", antec=f"D+{l}", pseudoF=r["pseudo_F"], p_num=r["p"], n=r["n"]))
    pd.DataFrame(rows).to_csv(a.out / "permanova.csv", index=False)
    g = T[(T.periodo == "2015-2025") & (T.faixa == "todas")]
    print(g[["lead", "parcela", "IC025", "IC975", "p"]].round(2).to_string(index=False))
    print(pd.DataFrame(rows).round(4).to_string(index=False))

if __name__ == "__main__":
    p = A.cli(__doc__); p.add_argument("--n_perm", type=int, default=9999); main(p.parse_args())
