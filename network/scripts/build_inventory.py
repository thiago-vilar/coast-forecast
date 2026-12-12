#!/usr/bin/env python3
"""Audita os Zarr v3 e emite um inventário assinado e reproduzível."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import numpy as np
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (LEVEL_VARS, NLAT, NLON, OCEAN_CHANNELS, PRESSURE_LEVELS,
                    SURFACE_VARS, get_config)
from oceanatmo.zarr_reader import StorePool


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def inspect_store(path: Path, kind: str) -> dict:
    from oceanatmo.zarr_reader import ZarrStore

    store = ZarrStore(path, cache_bytes=20_000_000)
    store.validate_coordinates()
    variables = store.variables()
    required = ((SURFACE_VARS + LEVEL_VARS) if kind == "ERA5" else OCEAN_CHANNELS)
    missing = sorted(set(required) - set(variables))
    if missing:
        raise RuntimeError(f"{path.name}: variáveis ausentes: {missing}")

    shapes = {name: list(store.shape(name)) for name in required}
    if kind == "ERA5":
        for name in SURFACE_VARS:
            if tuple(shapes[name][1:]) != (NLAT, NLON):
                raise RuntimeError(f"{path.name}/{name}: shape inesperado {shapes[name]}")
        for name in LEVEL_VARS:
            if tuple(shapes[name][1:]) != (len(PRESSURE_LEVELS), NLAT, NLON):
                raise RuntimeError(f"{path.name}/{name}: shape inesperado {shapes[name]}")
    else:
        for name in OCEAN_CHANNELS:
            if tuple(shapes[name][1:]) != (NLAT, NLON):
                raise RuntimeError(f"{path.name}/{name}: shape inesperado {shapes[name]}")

    dates = store.dates.astype("datetime64[D]")
    if kind == "ERA5":
        attributes = store.meta("tp").get("attributes", {})
        if (attributes.get("units") != "m"
                or attributes.get("daily_aggregation") != "sum of 24 hourly accumulations"
                or attributes.get("time_zone") != "UTC-03:00"):
            raise ValueError(f"{path.name}: contrato tp m/24h/UTC-03 não confirmado nos metadados")
    metadata_hashes = {"zarr.json": sha256(path / "zarr.json")}
    for name in sorted(set(required) | {"time", "latitude", "longitude"}):
        meta_file = path / name / "zarr.json"
        if meta_file.exists():
            metadata_hashes[f"{name}/zarr.json"] = sha256(meta_file)
    return {
        "store": path.name,
        "kind": kind,
        "variables": variables,
        "required_shapes": shapes,
        "attributes": {name: store.meta(name).get("attributes", {}) for name in required},
        "time": {"count": len(dates), "first": str(dates[0]), "last": str(dates[-1]),
                 "strictly_increasing": bool((dates[1:] > dates[:-1]).all())},
        "metadata_sha256": metadata_hashes,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Verifica os stores e emite INVENTORY_ID")
    ap.add_argument("--env-mode", choices=["local", "cluster"], default=None)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--quick", action="store_true",
                    help="inspeciona apenas primeiro e último store de cada fonte")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = get_config(args.env_mode, args.data_root)
    records = []
    coverage = {}
    for kind in ("ERA5", "ORAS5"):
        pool = StorePool(cfg.paths.data_root, kind, max_open=1, cache_bytes=20_000_000)
        years = pool.available_years()
        if not years:
            raise SystemExit(f"nenhum store {kind} em {cfg.paths.data_root}")
        chosen = sorted(set((years[0], years[-1]))) if args.quick else years
        coverage[kind] = {"first_year": years[0], "last_year": years[-1],
                          "store_count": len(years), "inspected_years": chosen}
        for year in chosen:
            records.append(inspect_store(cfg.paths.data_root / f"{kind}_Zarr_{year}.zarr", kind))
            print(f"[ok] {kind} {year}")

    identity = {
        "schema_version": 2,
        "coverage": coverage,
        "expected": {"surface": SURFACE_VARS, "pressure": LEVEL_VARS,
                     "levels_hpa": PRESSURE_LEVELS, "ocean": OCEAN_CHANNELS,
                     "grid": [NLAT, NLON]},
        "stores": records,
        "inspection": "metadata_quick" if args.quick else "metadata_full",
        "scope": "metadados, coordenadas e eixos temporais; NAO audita todos chunks/valores",
    }
    canonical = json.dumps(identity, sort_keys=True, ensure_ascii=False,
                           separators=(",", ":")).encode()
    payload = {**identity,
               "generated_at_utc": datetime.now(timezone.utc).isoformat(),
               "data_root_runtime": str(cfg.paths.data_root)}
    payload["INVENTORY_ID"] = "inventory:" + hashlib.sha256(canonical).hexdigest()
    out = (Path(args.out) if args.out else
           cfg.paths.artifacts_root / "inventory" / "inventory.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(out)
    print(f"{payload['INVENTORY_ID']}\n{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
