#!/usr/bin/env python3
"""Extrai campos mensais do ORAS5 (TSM e calor até 300 m) em grade de 0,5° para mapas de correlação.

Uso: python 02_extract_oras5_sst_heat.py --data-root <data_zarr> --out <arquivo.npz> [--passo 2]
"""
import argparse, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "network"))
from oceanatmo.zarr_reader import ZarrStore

ap = argparse.ArgumentParser()
ap.add_argument("--data-root", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--anos", nargs=2, type=int, default=[1959, 2025]); ap.add_argument("--passo", type=int, default=2)
a = ap.parse_args()
k = a.passo
out = {"sosstsst": [], "sohtc300": [], "meses": []}
for y in range(a.anos[0], a.anos[1] + 1):
    st = ZarrStore(os.path.join(a.data_root, f"ORAS5_Zarr_{y}.zarr"), cache_bytes=200_000_000)
    for v in ("sosstsst", "sohtc300"):
        arr = st.read(v, (slice(None), slice(None), slice(None)))
        out[v].append(arr[:, ::k, ::k].astype(np.float32))
    out["meses"] += [f"{y}-{m:02d}" for m in range(1, 13)]
    st.clear_cache()
lat = 30.0 - 0.25 * np.arange(241)[::k]; lon = -100.0 + 0.25 * np.arange(481)[::k]
np.savez_compressed(a.out, sosstsst=np.concatenate(out["sosstsst"]), sohtc300=np.concatenate(out["sohtc300"]),
                    meses=np.array(out["meses"]), lat=lat, lon=lon)
print("ok", np.concatenate(out["sosstsst"]).shape)
