"""Observed ocean before rain, without the network (1960-2025, 15 Mar-19 Oct).

(a) PERMANOVA: does the upstream ocean state (evaporation and SST in three boxes, standardized by calendar month
    over 1960-2014) differ between the INMET rainfall bands observed in the RMR 1-4 days later?
    Euclidean distance, labels permuted within calendar month in blocks of one month, 9999 permutations;
    replicate restricted to 2015-2025.
(b) Composites: standardized evaporation, SST and water vapour in the 7 days before the days with >= 20 mm,
    95% CI from 2000 bootstrap resamples of whole years.
Outputs  permanova_oceano_costeiro.csv, composicao_chuva_forte.csv
Inputs   series_caixas_1959_2025.npz (ERA5 box means), tp_alvo_1959_2025.npz (ERA5 daily rain, output grid)
"""
import time
import numpy as np, pandas as pd
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as A

def perm_rapida(X, g, estratos, blocos_id, n_perm, seed):
    X = np.asarray(X, float); N = len(g); mu = X.mean(0); sst = ((X - mu) ** 2).sum(); G = np.unique(g)
    def F(gr):
        ssw = sum(((X[gr == u] - X[gr == u].mean(0)) ** 2).sum() for u in G if (gr == u).any()); a = len(G)
        return ((sst - ssw) / (a - 1)) / (ssw / (N - a)), (sst - ssw) / sst
    F0, R2 = F(g); rng = np.random.default_rng(seed); grupos = []
    for s in np.unique(estratos):
        idx = np.flatnonzero(estratos == s); bb = blocos_id[idx]; ub = np.unique(bb)
        grupos.append((np.concatenate([idx[bb == b] for b in ub]), [idx[bb == b] for b in ub]))
    maior = 0
    for _ in range(n_perm):
        gp = g.copy()
        for dst, bl in grupos:
            src = np.concatenate([bl[k] for k in rng.permutation(len(bl))]); gp[dst] = g[src]
        maior += F(gp)[0] >= F0
    return F0, R2, (maior + 1) / (n_perm + 1)

def main(a):
    P = A.data_paths(a.data); a.out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    S = np.load(P["boxes"], allow_pickle=True); dts = np.array(S["dates"]).astype("datetime64[D]")
    ch = np.load(P["rain"]); assert (np.array(ch["dates"]).astype("datetime64[D]") == dts).all()
    with np.load(sorted((P["run"] / "emissoes").glob("????-??-??.npz"))[0]) as z: rc = z["rc"]
    rmax = np.nanmax(ch["tp"][:, rc[0], rc[1]].astype(float), 1)       # wettest of the 9 RMR cells
    cls = np.digitize(rmax, [1, 10, 20, 50, 100])                        # 0..5 = INMET bands
    mes = (dts.astype("datetime64[M]").astype(int) % 12) + 1; ano = dts.astype("datetime64[Y]").astype(int) + 1970
    doy = (dts - dts.astype("datetime64[Y]")).astype(int); jan = (ano >= 1960) & (doy >= 73) & (doy <= 292)
    VARS = {}
    for b in ("oceano_1d", "oceano_3d", "costa_ne"):
        VARS[f"evap|{b}"] = -S[f"slhf|{b}"] / 2.45e6; VARS[f"sst|{b}"] = S[f"sst|{b}"] - 273.15
    VARS["tcwv|oceano_1d"] = S["tcwv|oceano_1d"]
    def padroniza(x):
        z = np.full_like(x, np.nan)
        for m in range(1, 13):
            k = (mes == m) & (ano >= 1960) & (ano <= 2014); z[mes == m] = (x[mes == m] - np.nanmean(x[k])) / np.nanstd(x[k])
        return z
    Z = {k: padroniza(v) for k, v in VARS.items()}
    OC = ["evap|oceano_1d", "evap|oceano_3d", "evap|costa_ne", "sst|oceano_1d", "sst|oceano_3d", "sst|costa_ne"]
    bloco = ano * 100 + mes; rows = []
    for lag in (1, 2, 3, 4):                                             # ocean on d-lag, rain on d (lag 1 = D+0)
        idx = np.flatnonzero(jan); idx = idx[idx - lag >= 0]
        X = np.column_stack([Z[v][idx - lag] for v in OC]); ok = np.isfinite(X).all(1) & np.isfinite(rmax[idx])
        F0, R2, p = perm_rapida(X[ok], cls[idx][ok], mes[idx][ok], bloco[idx][ok], a.n_perm, 100 + lag)
        k2 = ok & (ano[idx] >= 2015)
        F2, R22, p2 = perm_rapida(X[k2], cls[idx][k2], mes[idx][k2], bloco[idx][k2], a.n_perm, 200 + lag)
        rows.append(dict(antec=f"D+{lag - 1}", defasagem_dias=lag, n=int(ok.sum()), pseudoF=F0, R2=R2, p=p,
                         n_2015=int(k2.sum()), pseudoF_2015=F2, R2_2015=R22, p_2015=p2))
        print(rows[-1]["antec"], round(F0, 1), p, f"{time.time() - t0:.0f} s", flush=True)
    pd.DataFrame(rows).to_csv(a.out / "permanova_oceano_costeiro.csv", index=False)
    ev = np.flatnonzero(jan & (rmax >= 20)); print("days with >= 20 mm:", len(ev))
    LAGS = np.arange(-7, 1); rngc = np.random.default_rng(5); anos_ev = ano[ev]; ua = np.unique(anos_ev); out = []
    for v in ["evap|oceano_3d", "evap|oceano_1d", "evap|costa_ne", "sst|oceano_1d", "tcwv|oceano_1d"]:
        M = np.array([[Z[v][e + l] for l in LAGS] for e in ev]); est = np.nanmean(M, 0); B = []
        for _ in range(2000):
            aa = rngc.choice(ua, len(ua)); sel = np.concatenate([np.flatnonzero(anos_ev == x) for x in aa]); B.append(np.nanmean(M[sel], 0))
        lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
        out += [dict(variavel=v, defasagem=int(l), media_padronizada=e, IC025=x, IC975=y) for l, e, x, y in zip(LAGS, est, lo, hi)]
    pd.DataFrame(out).to_csv(a.out / "composicao_chuva_forte.csv", index=False)

if __name__ == "__main__":
    p = A.cli(__doc__); p.add_argument("--n_perm", type=int, default=9999); main(p.parse_args())
