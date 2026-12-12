#!/usr/bin/env python3
"""Extração das séries por caixa (ERA5) e da chuva-alvo diária a partir dos stores Zarr.

Usa o MESMO leitor do treinamento (oceanatmo.zarr_reader.ZarrStore), sem xarray.
Para cada ano lê um subdomínio fixo (lat -0,5..-15,5; lon -40..-10; 61x121
células, exatamente 1 bloco de latitude e 2 de longitude nos chunks do store) e
grava:

  tp_alvo_<ano>.npy        chuva diária (mm/24h, UTC-03) no recorte-alvo 41x25
  series_<ano>.npz         médias diárias por caixa para 15 canais
  campos_<ano>.npz         campos do subdomínio somente nas datas pedidas
                           (lags D-3..D0 de dias extremos e de controles)

Uso:  python 01_extrair_series.py --data-root <data_zarr> --out <pasta> [--anos 1960 2025]
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve()
PROJ = HERE.parents[1] / "network"
sys.path.insert(0, str(PROJ))
from oceanatmo.zarr_reader import ZarrStore  # noqa: E402

LAT0, LON0, D = 30.0, -100.0, 0.25
def li(v): return int(round((LAT0 - v) / D))
def lj(v): return int(round((v - LON0) / D))

# subdomínio lido (índices globais da grade 241x481)
R0, R1 = 122, 183          # lat -0.5 .. -15.5
C0, C1 = 240, 361          # lon -40 .. -10
# recorte-alvo do modelo (config.DomainConfig.target_bbox)
TR0, TR1, TC0, TC1 = li(-2.0), li(-12.0) + 1, lj(-40.0), lj(-34.0) + 1

BOXES = {   # (N, S, W, E)
    "rmr_env":   (-7.0, -9.0, -35.5, -34.5),    # RMR e entorno costeiro
    "costa_ne":  (-5.0, -10.0, -36.0, -34.5),   # faixa leste costeira
    "oceano_1d": (-6.0, -10.0, -34.0, -30.0),   # oceano a montante (~1 dia de DOL)
    "oceano_3d": (-5.0, -12.0, -30.0, -20.0),   # oceano distante (~2-3 dias)
}
SURF = ["tp", "tcwv", "cape", "msl", "t2m", "u10", "v10", "sst", "slhf"]
LEVS = [("q", 0, "q850"), ("q", 1, "q500"), ("w", 0, "w850"), ("w", 1, "w500"),
        ("u", 0, "u850"), ("v", 0, "v850"), ("u", 2, "u200"), ("z", 1, "z500")]
FIELD_VARS = {"tp", "tcwv", "msl", "u850", "v850", "w500", "q850", "cape"}

def box_slices(b):
    n, s, w, e = b
    return slice(li(n) - R0, li(s) - R0 + 1), slice(lj(w) - C0, lj(e) - C0 + 1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--anos", nargs=2, type=int, default=[1960, 2025])
    ap.add_argument("--datas-campos", default=None, help="json com lista de datas YYYY-MM-DD")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    want = set(json.load(open(a.datas_campos))) if a.datas_campos else set()
    lat = LAT0 - D * np.arange(R0, R1); coslat = np.cos(np.deg2rad(lat))[:, None]
    for y in range(a.anos[0], a.anos[1] + 1):
        if (out / f"series_{y}.npz").exists():
            continue
        t0 = time.time()
        st = ZarrStore(os.path.join(a.data_root, f"ERA5_Zarr_{y}.zarr"), cache_bytes=400_000_000)
        dates = st.dates.astype("datetime64[D]")
        ds = [str(d) for d in dates]
        pick = [i for i, d in enumerate(ds) if d in want]
        series, fields = {}, {}
        def handle(name, arr):
            arr = arr.astype(np.float32)
            if name == "tp":
                arr = arr * 1000.0
                np.save(out / f"tp_alvo_{y}.npy", arr[:, TR0 - R0:TR1 - R0, TC0 - C0:TC1 - C0])
            for bn, b in BOXES.items():
                ys, xs = box_slices(b)
                sub = arr[:, ys, xs]
                wgt = np.broadcast_to(coslat[ys], sub.shape[1:])
                m = np.isfinite(sub)
                series[f"{name}|{bn}"] = (np.where(m, sub, 0) * wgt).sum((1, 2)) / (m * wgt).sum((1, 2)).clip(1e-9)
            if name in FIELD_VARS and pick:
                fields[name] = arr[pick]
        for v in SURF:
            handle(v, st.read(v, (slice(None), slice(R0, R1), slice(C0, C1))))
            st.clear_cache()
        for v, k, nm in LEVS:
            handle(nm, st.read(v, (slice(None), slice(k, k + 1), slice(R0, R1), slice(C0, C1)))[:, 0])
            st.clear_cache()
        np.savez_compressed(out / f"series_{y}.npz", dates=np.array(ds), **series)
        if pick:
            np.savez_compressed(out / f"campos_{y}.npz", dates=np.array([ds[i] for i in pick]), **fields)
        print(f"{y}: {len(ds)} dias, {len(pick)} campos, {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
