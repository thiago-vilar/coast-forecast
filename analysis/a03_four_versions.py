"""Skill of the four versions of each forecast (A original, O ocean of a donor day, T atmosphere of a donor day, OT both).

Output  quatro_versoes.csv: RPSS (%) of each version at D+0..D+3 and D+1-3, and the loss of skill without the ocean of
        the day, 100 (A - O) / A, with block-bootstrap 95% CI (1000 draws) and two-sided bootstrap p.
"""
import numpy as np, pandas as pd
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as A

def main(a):
    P = A.data_paths(a.data); a.out.mkdir(parents=True, exist_ok=True)
    R = A.carregar(P["run"]); CC = A.climatologia(P["rain"], R["rc"], R["datas"]); S = A.somas(R, CC); datas = R["datas"]; N = len(datas)
    rng = np.random.default_rng(7); sel = np.arange(N); bl = A.blocos(datas, sel)
    draws = [np.concatenate([bl[k] for k in rng.integers(len(bl), size=len(bl))]) for _ in range(1000)]
    def G4(ix, Ls):
        e = S["rps"][ix][:, :, Ls].sum((0, 2)); eC = S["rpsC"][ix][:, Ls].sum(); return 100 * (eC - e) / eC
    f = lambda G: 100 * (G[..., 0] - G[..., 1]) / G[..., 0]
    out = []
    for lab, Ls in [("D+0", [0]), ("D+1", [1]), ("D+2", [2]), ("D+3", [3]), ("D1-3", [1, 2, 3])]:
        g = G4(sel, Ls); B = np.array([G4(ix, Ls) for ix in draws]); fb = f(B)
        out.append(dict(lead=lab, A=g[0], O=g[1], T=g[2], OT=g[3], perda_oceano=f(g), lo=np.percentile(fb, 2.5),
                        hi=np.percentile(fb, 97.5), p=max(2 * min((fb <= 0).mean(), (fb >= 0).mean()), 1e-3)))
    T = pd.DataFrame(out); T.to_csv(a.out / "quatro_versoes.csv", index=False); print(T.round(2).to_string(index=False))

if __name__ == "__main__":
    main(A.cli(__doc__).parse_args())
