"""Blind test 2022-2025 (1315 issues) from the official evaluation of experiment 06 (network/evaluate.py).

Outputs
  teste_cego_por_antecedencia.csv  CRPS (mm) and RPS of the network, persistence and climatology, RMR and coastal grid, D+0..D+8
  teste_cego_confiabilidade.csv    reliability diagrams (coastal grid; 10 probability bins) for >=1, >=10, >=20 mm at every lead
  teste_cego_fss.csv               fractions skill score by spatial scale, threshold and lead
Input  experiment06_blindtest_2022_2025.json (written once, when the test period was opened)
"""
import json
import pandas as pd
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as A

def main(a):
    P = A.data_paths(a.data); a.out.mkdir(parents=True, exist_ok=True); d = json.load(open(P["blind"]))
    rows = []
    for area in ("rmr", "regional"):
        for ref in ("model", "persistence", "climatology"):
            for lead, v in d[area][ref]["per_lead"].items():
                rows.append(dict(area=area, previsao=ref, lead=lead, crps_mm=v.get("crps"), rps=v.get("rps"), mae_mm=v.get("mae_mm"), n_valid=v.get("n_valid")))
    T = pd.DataFrame(rows); T.to_csv(a.out / "teste_cego_por_antecedencia.csv", index=False)
    rel, fss = [], []
    for key, g in d["regional"]["model"]["grid"].items():
        lead, thr = key.split("|"); r = g.get("reliability") or {}
        for i, c in enumerate(r.get("bin_center", [])):
            rel.append(dict(lead=lead, limiar=thr, bin_center=c, forecast_mean=r["forecast_mean"][i], observed_freq=r["observed_freq"][i], weight=r["weight"][i]))
        f = g.get("fss") or {}
        for escala, v in (f.items() if isinstance(f, dict) else []):
            fss.append(dict(lead=lead, limiar=thr, escala=escala, fss=v))
    pd.DataFrame(rel).to_csv(a.out / "teste_cego_confiabilidade.csv", index=False)
    pd.DataFrame(fss).to_csv(a.out / "teste_cego_fss.csv", index=False)
    print(T[T.area == "rmr"].pivot(index="lead", columns="previsao", values="rps").round(4).to_string())

if __name__ == "__main__":
    main(A.cli(__doc__).parse_args())
