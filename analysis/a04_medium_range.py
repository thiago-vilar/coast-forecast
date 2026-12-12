"""Medium range: network skill and ocean share at every lead D+0..D+8, and paired PERMANOVA per lead.

Outputs  parcela_oceano_D0_D8.csv, permanova_pareada_D0_D8.csv (same methods as a02, all nine leads).
"""
import numpy as np, pandas as pd
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as A

def main(a):
    P = A.data_paths(a.data); a.out.mkdir(parents=True, exist_ok=True); A.NL = 9
    R = A.carregar(P["run"]); CC = A.climatologia(P["rain"], R["rc"], R["datas"]); S = A.somas(R, CC); datas = R["datas"]; N = len(datas)
    PER = {"2015-2025": np.arange(N), "teste": np.where(datas >= "2022-03-15")[0]}
    def share(ix, Ls, m=None):
        if m is None: e, eC = S["rps"][ix][:, :, Ls].sum((0, 2)), S["rpsC"][ix][:, Ls].sum()
        else: e, eC = S["bs"][ix][:, :, Ls, m].sum((0, 2)), S["bsC"][ix][:, Ls, m].sum()
        G = eC - e; o, t = A.shapley((G[0], G[1], G[2], G[3]))
        return (100 * o / (o + t) if (o + t) > 0 else np.nan), G[0] / eC, o
    rng = np.random.default_rng(2026); lin = []
    for pn, sel in PER.items():
        bl = A.blocos(datas, sel); draws = [np.concatenate([bl[k] for k in rng.integers(len(bl), size=len(bl))]) for _ in range(1000)]
        for faixa, m in [("todas", None)] + [(c, i) for i, c in enumerate(A.CLASSES[:-1])]:
            for lead, Ls in [(l, [l]) for l in range(9)] + [("D1-3", [1, 2, 3]), ("D4-8", [4, 5, 6, 7, 8])]:
                v, sk, fo = share(sel, Ls, m); B = np.array([share(ix, Ls, m) for ix in draws])
                lin.append(dict(periodo=pn, faixa=faixa, lead=str(lead), parcela=v, IC025=np.nanpercentile(B[:, 0], 2.5),
                                IC975=np.nanpercentile(B[:, 0], 97.5), acerto=sk, ac_lo=np.percentile(B[:, 1], 2.5), ac_hi=np.percentile(B[:, 1], 97.5),
                                p=max(2 * min((B[:, 2] <= 0).mean(), (B[:, 2] >= 0).mean()), 1e-3),
                                valida=(sk >= 0.02) if m is not None else (sk > 0)))
    T = pd.DataFrame(lin); T.to_csv(a.out / "parcela_oceano_D0_D8.csv", index=False)
    bid = np.zeros(N, int)
    for k_, b in enumerate(A.blocos(datas, np.arange(N))): bid[b] = k_
    rows = []
    for l in range(9):
        w = R["W"][:, l]; ws = np.maximum(w.sum(1, keepdims=True), 1e-9)
        XA = (S["PCL"][:, 0, l] * w[..., None]).sum(1) / ws; XO = (S["PCL"][:, 1, l] * w[..., None]).sum(1) / ws
        r = A.permanova_pareada(np.sqrt(np.clip(XA, 0, 1)), np.sqrt(np.clip(XO, 0, 1)), bid, n_perm=a.n_perm, seed=10 + l)
        rows.append(dict(lead=f"D+{l}", pseudoF=r["pseudo_F"], p=r["p"]))
    pd.DataFrame(rows).to_csv(a.out / "permanova_pareada_D0_D8.csv", index=False)
    t = T[(T.periodo == "2015-2025") & (T.faixa == "todas")]
    print(t[["lead", "acerto", "parcela", "IC025", "IC975"]].round(3).to_string(index=False))

if __name__ == "__main__":
    p = A.cli(__doc__); p.add_argument("--n_perm", type=int, default=9999); main(p.parse_args())
