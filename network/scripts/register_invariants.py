#!/usr/bin/env python3
"""Registra arquivos já obtidos/autorizados; não baixa nem acessa servidor."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import get_config
from oceanatmo.invariants import file_sha256, read_rmr_geometry, validate_field


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lsm", required=True, type=Path)
    ap.add_argument("--orography", required=True, type=Path)
    ap.add_argument("--orography-units", required=True, choices=["m", "m2_s2"])
    ap.add_argument("--rmr-geojson", required=True, type=Path,
                    help="união ou FeatureCollection SOMENTE dos municípios escolhidos")
    ap.add_argument("--source-url", required=True, help="proveniência ERA5 dos invariantes")
    ap.add_argument("--rmr-source-url", required=True)
    ap.add_argument("--acquired-at", required=True, help="data de aquisição AAAA-MM-DD")
    ap.add_argument("--administrative-definition", required=True,
                    help="fonte/data/lista de municípios usada no recorte")
    ap.add_argument("--confirm-grid", action="store_true",
                    help="confirma centros lat 30..-30, lon -100..20, passo 0.25 e ordem dos eixos")
    ap.add_argument("--env-mode", choices=["local", "cluster"])
    args = ap.parse_args()
    if not args.confirm_grid:
        ap.error("confirme/regrade os campos de entrada antes de usar --confirm-grid")
    dt.date.fromisoformat(args.acquired_at)
    land = np.load(args.lsm, allow_pickle=False).astype(np.float32)
    oro = np.load(args.orography, allow_pickle=False).astype(np.float32)
    if args.orography_units == "m2_s2":
        oro = oro / np.float32(9.80665)
    validate_field(land, "lsm")
    validate_field(oro, "orography")
    read_rmr_geometry(args.rmr_geojson)
    cfg = get_config(args.env_mode, require_data=False)
    root = cfg.paths.artifacts_root / "invariants"
    root.mkdir(parents=True, exist_ok=True)
    for name in ("lsm.npy", "orography.npy", "rmr.geojson", "manifest.json"):
        if (root / name).exists():
            raise FileExistsError(f"preserve/versione os invariantes existentes antes de registrar: {root / name}")
    np.save(root / "lsm.npy", land)
    np.save(root / "orography.npy", oro)
    shutil.copyfile(args.rmr_geojson, root / "rmr.geojson")
    sources = {"lsm.npy": args.lsm, "orography.npy": args.orography,
               "rmr.geojson": args.rmr_geojson}
    manifest = {
        "schema_version": 1, "grid_confirmed": True,
        "grid": {"shape": [241, 481], "lat0": 30, "lon0": -100,
                 "dlat": -0.25, "dlon": 0.25, "crs": "EPSG:4326", "cells": "centers"},
        "orography_output_units": "m", "orography_input_units": args.orography_units,
        "administrative_definition": args.administrative_definition,
        "note": "Proveniência declarada pelo operador; checksum não autentica a autoridade da fonte.",
        "files": {name: {"sha256": file_sha256(root / name),
                         "input_sha256": file_sha256(source),
                         "source_url": args.rmr_source_url if name == "rmr.geojson" else args.source_url,
                         "acquired_at": args.acquired_at} for name, source in sources.items()},
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(root / "manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
