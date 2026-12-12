"""Shared routines for the attribution and verification analyses (paper: Vilar, IEEE Access).

Reads the per-issue files written by experiments/permutation/permute_donor_day.py
(emissoes/YYYY-MM-DD.npz + plano.json) and the daily ERA5 target (tp_alvo_1959_2025.npz).

Contents (unchanged from the code that produced the paper):
  carregar      load the 3872 issues: probabilities of conditions A, O, T, OT at the 9 RMR cells
  climatologia  daily climatology 1960-2014, +-15-day window, per cell
  somas         per-issue weighted RPS and Brier sums for the six INMET bands
  shapley       two-player Shapley split of skill between ocean and atmosphere
  blocos        blocks of up to 30 consecutive issue days for the block bootstrap
  permanova     one-factor PERMANOVA (Anderson 2001) with stratified block permutations
  permanova_pareada  paired PERMANOVA (with vs without ocean on the same dates), block sign flips
  bh            Benjamini-Hochberg q-values
Added for the release: auc (rank AUC), hss (Heidke skill score), data_paths.
"""
import json, argparse
from pathlib import Path
import numpy as np, pandas as pd

LIMITES = (1, 10, 20, 50, 100)                       # fronteiras das 6 faixas (INMET: aviso amarelo até 50 mm/dia,
CLASSES = ["<1", "1–10", "10–20", "20–50", "50–100", "≥100"]   # laranja 50–100, vermelho >100 mm/dia)

NL = 4  # antecedências lidas (D+0..D+NL-1); 9 para o médio prazo

def carregar(pasta):
    pl = json.load(open(Path(pasta) / "plano.json")); lim = pl["limiares"]; J = [lim.index(t) for t in LIMITES]
    fs = sorted((Path(pasta) / "emissoes").glob("????-??-??.npz")); datas = np.array([f.stem for f in fs])
    with np.load(fs[0]) as z: rc = z["rc"]; C = z["p"].shape[0]; K = z["p"].shape[-1]
    P = np.zeros((len(fs), C, NL, 5, K), np.float32); O = np.zeros((len(fs), NL, K), np.float32); W = np.zeros((len(fs), NL, K))
    costa = None
    for i, f in enumerate(fs):
        with np.load(f) as z:
            P[i] = z["p"][:, :NL][:, :, J]; O[i] = z["obs"][:NL]; W[i] = z["w"][None] * (z["val"][:NL] & np.isfinite(z["obs"][:NL]))
            if "costa" in z.files:
                costa = np.zeros((len(fs), len(z["costa"])), np.float32) if costa is None else costa; costa[i] = z["costa"]
    return dict(plano=pl, datas=datas, rc=rc, P=np.minimum.accumulate(np.clip(P, 0, 1), axis=3), O=O, W=W, costa=costa)

def cum2cls(pc):
    return np.concatenate([1 - pc[..., :1], pc[..., :-1] - pc[..., 1:], pc[..., -1:]], -1)

def climatologia(arquivo_chuva, rc, datas):
    ch = np.load(arquivo_chuva); td = ch["dates"]; tp = ch["tp"][:, rc[0], rc[1]].astype(np.float32)
    an = np.array([int(str(d)[:4]) for d in td]); doy = np.array([(np.datetime64(str(d)) - np.datetime64(str(d)[:4] + "-01-01")).astype(int) for d in td])
    tr = (an >= 1960) & (an <= 2014); K = tp.shape[1]; cl = np.zeros((366, K, 5), np.float32)
    for dd in range(366):
        dist = np.minimum(abs(doy - dd), 366 - abs(doy - dd)); x = tp[tr & (dist <= 15)]; ok = np.isfinite(x); nn = np.maximum(ok.sum(0), 1)
        for j, t in enumerate(LIMITES): cl[dd, :, j] = ((x >= t) & ok).sum(0) / nn
    CC = np.zeros((len(datas), NL, K, 5), np.float32)
    for i, d in enumerate(datas):
        for l in range(NL):
            vd = np.datetime64(d) + np.timedelta64(l, "D"); CC[i, l] = cl[(vd - np.datetime64(str(vd)[:4] + "-01-01")).astype(int)]
    return np.minimum.accumulate(CC, axis=-1)

def somas(R, CC):
    """Somas por data (N, cond, lead): RPS (média sobre as 5 fronteiras, como no experimento 06) e Brier por faixa."""
    P = np.moveaxis(R["P"], 3, -1)                                # N,C,L,K,5
    Oc = np.where(np.isfinite(R["O"]), R["O"], -1); OC = np.stack([Oc >= t for t in LIMITES], -1).astype(np.float32)
    W = R["W"]; Wk = W[:, None]
    rps = (((P - OC[:, None]) ** 2).mean(-1) * Wk).sum(-1); rpsC = (((CC - OC) ** 2).mean(-1) * W).sum(-1)
    ocl = (Oc[..., None] >= np.r_[-np.inf, LIMITES][None, None, None, :]).sum(-1) - 1
    OH = np.stack([ocl == m for m in range(6)], -1).astype(np.float32)
    bs = (((cum2cls(P) - OH[:, None]) ** 2) * Wk[..., None]).sum(-2); bsC = (((cum2cls(CC) - OH) ** 2) * W[..., None]).sum(-2)
    return dict(rps=rps, rpsC=rpsC, bs=bs, bsC=bsC, ws=W.sum(-1), ocl=ocl, OH=OH, PCL=cum2cls(P))

def shapley(G):
    """G: acerto (referência − escore) das condições A, O, T, OT. Devolve φ_oceano, φ_atmosfera."""
    A, O, T, OT = G
    return 0.5 * ((A - O) + (T - OT)), 0.5 * ((A - T) + (O - OT))

def blocos(datas, sel, maximo=30):
    sel = sel[np.argsort(datas[sel])]; dd = datas[sel].astype("datetime64[D]"); cortes = [0]
    for k in range(1, len(sel)):
        if dd[k] - dd[k - 1] != np.timedelta64(1, "D") or k - cortes[-1] >= maximo: cortes.append(k)
    return [sel[a:b] for a, b in zip(cortes, cortes[1:] + [len(sel)])]

def permanova(X, grupos, estratos=None, blocos_id=None, n_perm=9999, seed=0):
    """PERMANOVA de um fator com distância euclidiana (Anderson 2001), calculada pelos centróides (equivalente exato).
    Permuta os rótulos dentro de cada estrato; com blocos_id, permuta blocos inteiros de rótulos (dependência temporal)."""
    X = np.asarray(X, float); g = np.asarray(grupos); N = len(g)
    def F(gr):
        mu = X.mean(0); sst = ((X - mu) ** 2).sum(); ssw = 0.0; a = 0
        for u in np.unique(gr):
            m = gr == u
            if m.any(): ssw += ((X[m] - X[m].mean(0)) ** 2).sum(); a += 1
        return ((sst - ssw) / (a - 1)) / (ssw / (N - a)), (sst - ssw) / sst
    F0, R2 = F(g); rng = np.random.default_rng(seed); est = np.zeros(N, int) if estratos is None else np.asarray(estratos)
    bid = np.arange(N) if blocos_id is None else np.asarray(blocos_id); maior = 0
    for _ in range(n_perm):
        gp = g.copy()
        for s in np.unique(est):
            idx = np.flatnonzero(est == s); bl = [idx[bid[idx] == b] for b in np.unique(bid[idx])]
            ordem = rng.permutation(len(bl)); src = np.concatenate([bl[k] for k in ordem]); dst = np.concatenate(bl)
            n_ = min(len(src), len(dst)); gp[dst[:n_]] = g[src[:n_]]
        maior += F(gp)[0] >= F0
    return dict(pseudo_F=F0, R2=R2, p=(maior + 1) / (n_perm + 1), n=N)

def permanova_pareada(Xa, Xb, blocos_id, n_perm=9999, seed=0):
    """Duas condições medidas nas mesmas datas: remove o efeito de cada data e testa a diferença entre condições.
    Sob H0 as condições são trocáveis dentro de cada data; troca-se o sinal por bloco de datas."""
    D = np.asarray(Xa, float) - np.asarray(Xb, float); N = len(D); bid = np.asarray(blocos_id)
    def F(Dm):
        ssa = N * ((Dm.mean(0) / 2) ** 2).sum() * 2; ssr = ((Dm - Dm.mean(0)) ** 2).sum() / 2
        return ssa / (ssr / (N - 1))
    F0 = F(D); rng = np.random.default_rng(seed); ub = np.unique(bid); maior = 0
    for _ in range(n_perm):
        s = rng.choice([-1.0, 1.0], len(ub)); maior += F(D * s[np.searchsorted(ub, bid)][:, None]) >= F0
    return dict(pseudo_F=F0, p=(maior + 1) / (n_perm + 1), n=N)

def bh(p):
    """Correção de Benjamini–Hochberg: valores q."""
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); q = p[o] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]; out = np.empty(n); out[o] = np.minimum(q, 1); return out


def auc(s, y):
    """Area under the ROC curve from ranks (ties averaged)."""
    from scipy.stats import rankdata
    y = np.asarray(y, bool); n1 = y.sum(); n0 = len(y) - n1
    return (rankdata(s)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan


def hss(M):
    """Heidke skill score of a contingency matrix (rows observed, columns forecast)."""
    n = M.sum(); pc = np.trace(M) / n; pe = (M.sum(0) * M.sum(1)).sum() / n ** 2
    return (pc - pe) / (1 - pe)


def data_paths(data):
    """Standard file names inside the data folder (see docs/data.md and the Zenodo data record)."""
    d = Path(data)
    return dict(run=d / "permutation_run", rain=d / "tp_alvo_1959_2025.npz", boxes=d / "series_caixas_1959_2025.npz",
                oras_a=d / "oras5_mensal_0p5.npz", oras_b=d / "oras5_sal_mld_0p5.npz",
                blind=d / "experiment06_blindtest_2022_2025.json")


def cli(description):
    """Common command line: --data (input folder) and --out (default: ../results)."""
    import argparse
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--data", type=Path, required=True, help="folder with the inputs listed in docs/data.md")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "results")
    return p
