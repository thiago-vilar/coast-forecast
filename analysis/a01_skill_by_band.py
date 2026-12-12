"""Skill of the network by INMET rainfall band (Table/Fig. of the paper), D+0 to D+3, 2015-2025 and blind test.

Outputs
  acerto_faixas_inmet.csv  RPSS (all bands) and BSS / AUC per band, with block-bootstrap 95% CI (1000 draws, 30-day blocks)
  matriz_confusao_D1_teste.csv  Fig. 3b: most likely band at D+1 vs observed band, blind test, row %
  matriz_classes.csv       most-likely band x observed band (5 classes, >=50 merged): exact-band accuracy, fixed 1-10 mm answer, HSS
Forecasts: condition A (original network) of the permutation run, i.e. the experiment-06 checkpoint with EMA weights.
Climatology: daily 1960-2014, +-15-day window, per cell.
"""
import numpy as np, pandas as pd
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as A

def main(a):
    P = A.data_paths(a.data); a.out.mkdir(parents=True, exist_ok=True)
    R = A.carregar(P["run"]); R["P"] = R["P"][:, :1]                        # condition A only
    CC = A.climatologia(P["rain"], R["rc"], R["datas"]); S = A.somas(R, CC); datas = R["datas"]; N = len(datas)
    PER = {"2015-2025": np.arange(N), "teste 2022-2025": np.where(datas >= "2022-03-15")[0]}
    def met(ix):
        o = {}
        for l in range(4):
            o[("RPSS", l, "todas")] = 1 - S["rps"][ix, 0, l].sum() / S["rpsC"][ix, l].sum()
            for m, c in enumerate(A.CLASSES):
                o[("BSS", l, c)] = 1 - S["bs"][ix, 0, l, m].sum() / S["bsC"][ix, l, m].sum()
        return o
    rows = []; rng = np.random.default_rng(2026); val = R["W"] > 0
    for pn, sel in PER.items():
        bl = A.blocos(datas, sel); est = met(sel)
        B = [met(np.concatenate([bl[k] for k in rng.integers(len(bl), size=len(bl))])) for _ in range(1000)]
        for k, v in est.items():
            b = np.array([x[k] for x in B])
            rows.append(dict(periodo=pn, medida=k[0], lead=k[1], classe=k[2], valor=v, IC025=np.percentile(b, 2.5), IC975=np.percentile(b, 97.5)))
        for l in range(4):
            m = val[sel, l]
            for ci, c in enumerate(A.CLASSES):
                y = (S["ocl"][sel, l] == ci)[m]; s_ = S["PCL"][sel, 0, l][..., ci][m]
                dias = int(((S["ocl"][sel, l] == ci) & val[sel, l]).any(1).sum()); cd = float((R["W"][sel, l] * (S["ocl"][sel, l] == ci)).sum())
                rows.append(dict(periodo=pn, medida="AUC", lead=l, classe=c, valor=A.auc(s_, y), IC025=np.nan, IC975=np.nan,
                                 dias_com_classe=dias, celula_dias=cd))
    T1 = pd.DataFrame(rows); T1.to_csv(a.out / "acerto_faixas_inmet.csv", index=False)
    # most-likely band (5 classes, >=50 merged) x observed band, weighted cell-days
    CLS = ["<1", "1–10", "10–20", "20–50", "≥50"]
    PCL = np.concatenate([S["PCL"][..., :4], S["PCL"][..., 4:].sum(-1, keepdims=True)], -1)
    CCL = A.cum2cls(CC); CCL = np.concatenate([CCL[..., :4], CCL[..., 4:].sum(-1, keepdims=True)], -1)
    OCLS = np.minimum(S["ocl"], 4); W = R["W"]; mats = []
    for pn, sel in (("teste 2022-2025", PER["teste 2022-2025"]), ("2015-2025", PER["2015-2025"])):
        for l in range(4):
            M = np.zeros((5, 5)); Mc = np.zeros((5, 5)); ww = W[sel, l]; ob = OCLS[sel, l]
            np.add.at(M, (ob.ravel(), PCL[sel, 0, l].argmax(-1).ravel()), ww.ravel())
            np.add.at(Mc, (ob.ravel(), CCL[sel, l].argmax(-1).ravel()), ww.ravel())
            rec = np.diag(M) / M.sum(1)
            mats.append(dict(periodo=pn, lead=l, acerto=np.trace(M) / M.sum(), acerto_resposta_fixa_1a10=M[:, 1].sum() / M.sum(),
                             HSS=A.hss(M), HSS_climatologia=A.hss(Mc), **{f"acerto_{c}": r for c, r in zip(CLS, rec)},
                             **{f"prevista_{c}_pct": 100 * M[:, j].sum() / M.sum() for j, c in enumerate(CLS)}))
    MT = pd.DataFrame(mats); MT.to_csv(a.out / "matriz_classes.csv", index=False)
    # Fig. 3b: most likely band one day ahead vs observed band, blind test, % of each observed row (6 bands)
    sel = PER["teste 2022-2025"]; Mx = np.zeros((6, 6))
    np.add.at(Mx, (S["ocl"][sel, 1].ravel(), S["PCL"][sel, 0, 1].argmax(-1).ravel()), R["W"][sel, 1].ravel())
    pd.DataFrame(Mx / np.maximum(Mx.sum(1, keepdims=True), 1e-9) * 100, index=A.CLASSES, columns=A.CLASSES).to_csv(a.out / "matriz_confusao_D1_teste.csv")
    t = T1[(T1.periodo == "2015-2025") & (T1.medida == "RPSS")]
    print("RPSS 2015-2025 D+0..D+3 (%):", (100 * t.valor).round(1).tolist())
    print(MT[["periodo", "lead", "acerto", "acerto_resposta_fixa_1a10", "HSS"]].round(3).to_string(index=False))

if __name__ == "__main__":
    main(A.cli(__doc__).parse_args())
