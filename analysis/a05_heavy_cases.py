"""The 15 days with >= 50 mm in some RMR cell (2015-2025): forecast probability of >10/20/50 mm at D+0..D+3.

Output  casos_D0_D3.csv: per event and lead, the RMR-weighted probability (original network, condition A),
        its maximum over the RMR cells, the same with the ocean of a donor day (condition O), and observed rain.
Also prints the median of the highest P(>=20 mm) over the RMR cells by lead (paper: 52, 8.8, ~5, ~5%) and the
share of days with >= 20 mm in some RMR cell (paper: 2.2%).
"""
import json
import numpy as np, pandas as pd
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as A

EVENTOS = ["2016-05-09", "2017-05-26", "2017-06-29", "2019-02-13", "2019-06-16", "2019-06-17", "2020-06-08", "2020-06-19",
           "2022-05-28", "2022-05-29", "2022-06-22", "2024-02-28", "2024-03-30", "2024-07-06", "2025-08-15"]

def main(a):
    P = A.data_paths(a.data); a.out.mkdir(parents=True, exist_ok=True)
    lim = json.load(open(P["run"] / "plano.json"))["limiares"]; E = P["run"] / "emissoes"; rows = []
    for e in EVENTOS:
        for l in range(4):
            f = E / f"{np.datetime64(e) - np.timedelta64(l, 'D')}.npz"
            if not f.exists(): rows.append(dict(evento=e, lead=l, falta=True)); continue
            with np.load(f) as z:
                W = z["w"] * z["val"][l]; W = W / W.sum(); r = dict(evento=e, lead=l, obs_rmr=float((z["obs"][l] * W).sum()))
                for t in (10, 20, 50):
                    j = lim.index(t)
                    r[f"pA_{t}"] = float((z["p"][0, l, j] * W).sum()); r[f"pO_{t}"] = float((z["p"][1, l, j] * W).sum())
                    r[f"pmaxA_{t}"] = float(z["p"][0, l, j][W > 0].max())
            rows.append(r)
    d = pd.DataFrame(rows); d.to_csv(a.out / "casos_D0_D3.csv", index=False)
    print("median of the highest P(>=20 mm) over the RMR cells, D+0..D+3 (%):",
          [round(100 * d[d.lead == l].pmaxA_20.median(), 1) for l in range(4)])
    R = A.carregar(P["run"]); o20 = (np.where(np.isfinite(R["O"]), R["O"], -1) >= 20) & (R["W"] > 0)
    print("ordinary day: share of issue days with >= 20 mm in some RMR cell (%):", round(100 * float(o20[:, 0].any(1).mean()), 2))

if __name__ == "__main__":
    main(A.cli(__doc__).parse_args())
