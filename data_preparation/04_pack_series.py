#!/usr/bin/env python3
"""Join the yearly outputs of 01_extract_era5_series.py into the two files used by the analyses:
  series_caixas_1959_2025.npz  dates + "<variable>|<box>" daily box means (17 ERA5 variables x 4 boxes)
  tp_alvo_1959_2025.npz        dates + tp [days, 41, 25] daily rain (mm) on the network's output grid
Usage: python 04_pack_series.py EXTRACT_DIR [--anos 1959 2025]
Note: the original files were joined with an equivalent one-off command that was not kept; this script reproduces the
same layout. Compare its SHA-256-independent content with the Zenodo files using np.array_equal if in doubt.
"""
import argparse
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser(); p.add_argument("pasta", type=Path); p.add_argument("--anos", nargs=2, type=int, default=[1959, 2025])
a = p.parse_args(); anos = range(a.anos[0], a.anos[1] + 1)
S = [np.load(a.pasta / f"series_{y}.npz") for y in anos]
chaves = [k for k in S[0].files if k != "dates"]
datas = np.concatenate([z["dates"] for z in S])
np.savez_compressed(a.pasta / f"series_caixas_{a.anos[0]}_{a.anos[1]}.npz", dates=datas,
                    **{k: np.concatenate([z[k] for z in S]) for k in chaves})
tp = np.concatenate([np.load(a.pasta / f"tp_alvo_{y}.npy") for y in anos])
assert len(tp) == len(datas)
np.savez_compressed(a.pasta / f"tp_alvo_{a.anos[0]}_{a.anos[1]}.npz", tp=tp, dates=datas)
print(len(datas), "days;", len(chaves), "series")
