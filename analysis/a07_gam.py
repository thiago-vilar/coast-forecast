"""Generalized additive model (logistic, penalized cubic splines) for >= 20 mm in some RMR cell, 1-4 days ahead,
using the network's own inputs, as an external check of the attribution (1979-2025, 15 Mar-19 Oct).

Predictors  17 ERA5 variables in 4 boxes (day D-1) + 5 ORAS5 fields in 3 sea boxes (last complete month), all
            standardized by calendar month, plus a periodic spline of the day of year.
Validation  leave-5-years-out; Brier score against the seasonal model (day of year only).
Ocean group as in the network permutation: sst, slhf and the 5 ORAS5 fields.
Outputs     gam_rede_bootstrap.csv     AUC, Brier gain, and loss when each variable or group is removed (1000 year resamples)
            gam_parcela_oceano.csv     share of the full model's gain lost without the ocean group (95% CI)
            gam_particao_tres_partes.csv  gain split into ocean-only, shared and atmosphere-only parts (95% CI)
            gam_rede_previsoes_cv.pkl  out-of-sample probabilities of every model (input of the two tables above)
Inputs      series_caixas_1959_2025.npz, tp_alvo_1959_2025.npz, oras5_mensal_0p5.npz, oras5_sal_mld_0p5.npz
"""
import pickle, time
import numpy as np, pandas as pd
from sklearn.preprocessing import SplineTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as A

BOX = {"costa_ne": (-5.0, -10.0, -36.0, -34.5), "oceano_1d": (-6.0, -10.0, -34.0, -30.0), "oceano_3d": (-5.0, -12.0, -30.0, -20.0)}
CX = ["rmr_env", "costa_ne", "oceano_1d", "oceano_3d"]
OCEANO_REDE = ["sst", "slhf", "sosstsst", "sohtc300", "sosaline", "somxl010", "sossheig"]

def caixa_oras(Z, var):
    lat, lon = Z["lat"], Z["lon"]; out = {}
    for b, (n, s, w, e) in BOX.items():
        mi = (lat <= n + 1e-6) & (lat >= s - 1e-6); mj = (lon >= w - 1e-6) & (lon <= e + 1e-6)
        sub = Z[var][:, mi][:, :, mj]; wt = np.cos(np.deg2rad(lat[mi]))[:, None] * np.ones(mj.sum())
        ok = np.isfinite(sub); out[b] = (np.where(ok, sub, 0) * wt).sum((1, 2)) / (ok * wt).sum((1, 2)).clip(1e-9)
        out[b][(ok.sum((1, 2)) == 0)] = np.nan
    return pd.Index(Z["meses"].astype(str)), out

def main(a):
    P = A.data_paths(a.data); a.out.mkdir(parents=True, exist_ok=True)
    S = np.load(P["boxes"]); dts = pd.to_datetime(S["dates"].astype(str)); N = len(dts)
    T = np.load(P["rain"]); chuva = np.nanmax(T["tp"][:, 23:26, 19:22].reshape(N, -1), 1)
    ERA = sorted({k.split("|")[0] for k in S.files if "|" in k} - {"dates"})
    ORAS = {}
    for Z, vs in ((np.load(P["oras_a"]), ["sosstsst", "sohtc300"]), (np.load(P["oras_b"]), ["sosaline", "somxl010", "sossheig"])):
        meses, _ = caixa_oras(Z, vs[0])
        for v in vs:
            _, cx = caixa_oras(Z, v)
            alvo = (dts + pd.Timedelta(days=1)).to_period("M") - 1          # issue D sees the last complete month before D
            pos = meses.get_indexer(alvo.astype(str))
            for b, serie in cx.items():
                x = np.full(N, np.nan); ok = pos >= 0; x[ok] = serie[pos[ok]]; ORAS[f"{v}|{b}"] = x
    mes = dts.month.values; ano = dts.year.values; doy = dts.dayofyear.values
    def zmes(x):
        z = np.full(N, np.nan)
        for m in range(1, 13):
            k = (mes == m) & np.isfinite(x); z[mes == m] = (x[mes == m] - x[k].mean()) / x[k].std()
        return z
    COLS = {f"{v}|{b}": zmes(S[f"{v}|{b}"].astype(float)) for v in ERA for b in CX}
    COLS.update({k: zmes(v) for k, v in ORAS.items()})
    VARCOLS = {v: [c for c in COLS if c.split("|")[0] == v] for v in ERA + ["sosstsst", "sohtc300", "sosaline", "somxl010", "sossheig"]}
    janela = ((mes > 3) | ((mes == 3) & (dts.day >= 15))) & ((mes < 10) | ((mes == 10) & (dts.day <= 19))) & (ano >= 1960)
    X_all = np.column_stack(list(COLS.values())); nomes_cols = list(COLS)
    sp = SplineTransformer(n_knots=5, degree=3, extrapolation="linear").fit(np.array([[-3.5], [3.5]]))
    spd = SplineTransformer(n_knots=6, degree=3, extrapolation="periodic").fit(np.array([[1], [366]]))
    def base(X, d):
        Xc = np.clip(np.nan_to_num(X), -3.5, 3.5)
        return np.hstack([spd.transform(d[:, None])] + [sp.transform(Xc[:, [j]]) for j in range(X.shape[1])])
    per = janela & (ano >= 1979)
    MODELOS = {"completo": list(COLS)}
    for v, cs in VARCOLS.items(): MODELOS[f"sem {v}"] = [c for c in COLS if c not in cs]
    oc = [c for v in OCEANO_REDE for c in VARCOLS[v]]
    MODELOS["sem oceano"] = [c for c in COLS if c not in oc]; MODELOS["só oceano"] = oc; MODELOS["só época"] = []
    idx_col = {c: j for j, c in enumerate(nomes_cols)}; PRED = {}; t0 = time.time()
    for L in range(4):
        k = L + 1; i = np.where(per)[0]; i = i[i + k < N]; y = (chuva[i + k] >= 20).astype(int); an = ano[i]; g = (an - 1979) // 5
        PRED[L] = {"y": y, "ano": an}
        for nome, cs in MODELOS.items():
            X = X_all[i][:, [idx_col[c] for c in cs]] if cs else np.empty((len(i), 0)); p = np.zeros(len(y))
            for gg in np.unique(g):
                te = g == gg
                m = LogisticRegression(C=0.03, max_iter=500).fit(base(X[~te], doy[i][~te]), y[~te]); p[te] = m.predict_proba(base(X[te], doy[i][te]))[:, 1]
            PRED[L][nome] = p
        print(f"D+{L}: {len(y)} days, {y.sum()} with >=20 mm, AUC full {roc_auc_score(y, PRED[L]['completo']):.3f}, {time.time() - t0:.0f} s", flush=True)
    pickle.dump(PRED, open(a.out / "gam_rede_previsoes_cv.pkl", "wb"))
    # bootstrap of whole years: AUC, Brier gain over season, loss when removing each variable/group
    rng = np.random.default_rng(11); linhas = []; bs = lambda y, p: ((p - y) ** 2).mean()
    for L, D in PRED.items():
        y, an = D["y"], D["ano"]; anos = np.unique(an); idx = {u: np.where(an == u)[0] for u in anos}
        amostras = [np.concatenate([idx[u] for u in rng.choice(anos, len(anos))]) for _ in range(1000)]
        for nome in [k for k in D if k not in ("y", "ano")]:
            p = D[nome]; pc = D["completo"]; p0 = D["só época"]; Ba, Bb = [], []
            for s in amostras:
                Ba.append(roc_auc_score(y[s], pc[s]) - roc_auc_score(y[s], p[s])); Bb.append(100 * (bs(y[s], p[s]) - bs(y[s], pc[s])) / bs(y[s], p0[s]))
            Ba, Bb = np.array(Ba), np.array(Bb)
            linhas.append(dict(lead=f"D+{L}", modelo=nome, AUC=roc_auc_score(y, p), ganho_brier_vs_epoca=100 * (1 - bs(y, p) / bs(y, p0)),
                               perda_auc=roc_auc_score(y, pc) - roc_auc_score(y, p), perda_auc_lo=np.percentile(Ba, 2.5), perda_auc_hi=np.percentile(Ba, 97.5),
                               perda_brier=100 * (bs(y, p) - bs(y, pc)) / bs(y, p0), perda_brier_lo=np.percentile(Bb, 2.5),
                               perda_brier_hi=np.percentile(Bb, 97.5), p_perda=max(2 * min((Bb <= 0).mean(), (Bb >= 0).mean()), 0.001)))
    pd.DataFrame(linhas).to_csv(a.out / "gam_rede_bootstrap.csv", index=False)
    rng = np.random.default_rng(5); par = []
    for L, Dd in PRED.items():
        y, an = Dd["y"], Dd["ano"]; anos = np.unique(an); idx = {u: np.where(an == u)[0] for u in anos}
        f = lambda s: ((Dd["sem oceano"][s] - y[s]) ** 2).mean() - ((Dd["completo"][s] - y[s]) ** 2).mean()
        g = lambda s: ((Dd["só época"][s] - y[s]) ** 2).mean() - ((Dd["completo"][s] - y[s]) ** 2).mean()
        tudo = np.arange(len(y)); bs_ = []
        for _ in range(1000):
            s = np.concatenate([idx[u] for u in rng.choice(anos, len(anos))]); bs_.append(100 * f(s) / g(s))
        par.append(dict(lead=L, parcela=100 * f(tudo) / g(tudo), lo=np.percentile(bs_, 2.5), hi=np.percentile(bs_, 97.5)))
    pd.DataFrame(par).to_csv(a.out / "gam_parcela_oceano.csv", index=False)
    # three-part partition of the gain: ocean only, shared, atmosphere only
    rng = np.random.default_rng(21); out = []
    def partes(D, s):
        y = D["y"][s]; b = lambda k: ((D[k][s] - y) ** 2).mean()
        e0 = b("só época"); Gf = e0 - b("completo"); Ga = e0 - b("sem oceano"); Go = e0 - b("só oceano")
        uo, ua, sh = Gf - Ga, Gf - Go, Go + Ga - Gf
        return np.array([100 * uo / Gf, 100 * sh / Gf, 100 * ua / Gf, 100 * Gf / e0])
    for L, D in PRED.items():
        an = D["ano"]; anos = np.unique(an); idx = {u: np.where(an == u)[0] for u in anos}; tudo = np.arange(len(an))
        est = partes(D, tudo); Bs = np.array([partes(D, np.concatenate([idx[u] for u in rng.choice(anos, len(anos))])) for _ in range(1000)])
        lo, hi = np.percentile(Bs, [2.5, 97.5], axis=0)
        out.append(dict(lead=f"D+{L}", so_oceano=est[0], so_oceano_lo=lo[0], so_oceano_hi=hi[0], compartilhado=est[1], comp_lo=lo[1], comp_hi=hi[1],
                        so_atmosfera=est[2], atm_lo=lo[2], atm_hi=hi[2], oceano_total=est[0] + est[1],
                        oc_tot_lo=np.percentile(Bs[:, 0] + Bs[:, 1], 2.5), oc_tot_hi=np.percentile(Bs[:, 0] + Bs[:, 1], 97.5), ganho_total=est[3]))
    P3 = pd.DataFrame(out); P3.to_csv(a.out / "gam_particao_tres_partes.csv", index=False); print(P3.round(1).to_string(index=False))

if __name__ == "__main__":
    main(A.cli(__doc__).parse_args())
