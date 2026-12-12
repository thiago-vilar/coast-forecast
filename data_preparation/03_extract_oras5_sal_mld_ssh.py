#!/usr/bin/env python3
"""Extrai do ORAS5 a salinidade da superfície (sosaline), a profundidade da camada de mistura (somxl010) e a altura do
mar (sossheig), mensais, em grade de 0,5 grau, 1978-2025 (complementa 02_extract_oras5_sst_heat.py).
Uso: OAF_DATA_ROOT=/path/to/data_zarr python 03_extract_oras5_sal_mld_ssh.py OUT_DIR [limite_em_segundos]
Saída: OUT_DIR/oras5_sal_mld_0p5.npz (partes anuais em OUT_DIR/oras5_partes; relançar retoma)."""
import os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "network"))
from oceanatmo.zarr_reader import ZarrStore
DATA = Path(os.environ["OAF_DATA_ROOT"])
OUT = Path(sys.argv[1]); PART = OUT / "oras5_partes"; PART.mkdir(parents=True, exist_ok=True)
t0 = time.time(); lim = float(sys.argv[2]) if len(sys.argv) > 2 else 1e9
for y in range(1978, 2026):
    f = PART / f"oras5_{y}.npz"
    if f.exists():
        continue
    if time.time() - t0 > lim:
        print("limite; rode de novo"); sys.exit(0)
    st = ZarrStore(str(DATA / f"ORAS5_Zarr_{y}.zarr"), cache_bytes=200_000_000)
    out = {v: st.read(v, (slice(None), slice(None), slice(None)))[:, ::2, ::2].astype(np.float32) for v in ("sosaline", "somxl010", "sossheig")}
    np.savez_compressed(f, **out); st.clear_cache(); print(y, f"{time.time()-t0:.0f}s", flush=True)
zs = [np.load(PART / f"oras5_{y}.npz") for y in range(1978, 2026)]
np.savez_compressed(OUT / "oras5_sal_mld_0p5.npz",
                    **{v: np.concatenate([z[v] for z in zs]) for v in ("sosaline", "somxl010", "sossheig")},
                    meses=np.array([f"{y}-{m:02d}" for y in range(1978, 2026) for m in range(1, 13)]),
                    lat=30.0 - 0.5 * np.arange(121), lon=-100.0 + 0.5 * np.arange(241))
print("ok")
