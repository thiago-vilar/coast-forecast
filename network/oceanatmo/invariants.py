"""Registro local de invariantes fornecidos pelo usuário; nunca faz download."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def validate_field(array, name: str):
    if array.shape != (241, 481) or not np.isfinite(array).all():
        raise ValueError(f"{name}: esperado campo finito [241,481] na grade do inventário")
    if name == "lsm" and ((array < 0).any() or (array > 1).any()):
        raise ValueError("lsm: esperado fração contínua em [0,1]")


def read_rmr_geometry(path: Path):
    from shapely.geometry import shape
    from shapely.ops import unary_union

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    crs = payload.get("crs")
    if crs and not any(s in json.dumps(crs) for s in ("4326", "CRS84")):
        raise ValueError("GeoJSON da RMR deve estar em EPSG:4326/CRS84, longitude/latitude")
    if payload["type"] == "FeatureCollection":
        geometries = [shape(f["geometry"]) for f in payload["features"]]
    elif payload["type"] == "Feature":
        geometries = [shape(payload["geometry"])]
    else:
        geometries = [shape(payload)]
    if not geometries or any(g.is_empty or not g.is_valid or g.geom_type not in
                             ("Polygon", "MultiPolygon") for g in geometries):
        raise ValueError("RMR exige Polygon/MultiPolygon válido e não vazio")
    geometry = unary_union(geometries)
    w, s, e, n = geometry.bounds
    if not (-40 <= w < e <= -30 and -15 <= s < n <= 0):
        raise ValueError("polígono fora da região esperada; verifique CRS e ordem lon/lat")
    return geometry


def verify_invariants(artifacts_root: Path) -> dict:
    root = Path(artifacts_root) / "invariants"
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1 or not manifest.get("grid_confirmed"):
        raise ValueError("registro de invariantes ausente/incompatível")
    from config import NLAT, NLON, LAT0, LON0, DLAT, DLON
    expected_grid = {"shape": [NLAT, NLON], "lat0": LAT0, "lon0": LON0,
                     "dlat": DLAT, "dlon": DLON, "crs": "EPSG:4326", "cells": "centers"}
    if manifest.get("grid") != expected_grid:
        raise ValueError("grade registrada dos invariantes difere da grade da aplicação")
    if manifest.get("orography_output_units") != "m":
        raise ValueError("orografia registrada deve estar convertida para metros")
    if not manifest.get("administrative_definition"):
        raise ValueError("definição administrativa da RMR ausente")
    for name in ("lsm.npy", "orography.npy", "rmr.geojson"):
        record = manifest["files"][name]
        if file_sha256(root / name) != record["sha256"]:
            raise ValueError(f"invariante alterado após registro: {name}")
        if not record.get("source_url") or not record.get("acquired_at"):
            raise ValueError(f"proveniência incompleta: {name}")
    validate_field(np.load(root / "lsm.npy", allow_pickle=False), "lsm")
    validate_field(np.load(root / "orography.npy", allow_pickle=False), "orography")
    read_rmr_geometry(root / "rmr.geojson")
    return manifest


def verify_configured_invariants(cfg) -> dict:
    """Um override não pode herdar a certificação de outro arquivo registrado."""
    from config import configured_lsm_file, configured_orography_file
    manifest = verify_invariants(cfg.paths.artifacts_root)
    for name, selected in (("lsm.npy", configured_lsm_file(cfg.paths)),
                           ("orography.npy", configured_orography_file(cfg.paths))):
        if file_sha256(selected) != manifest["files"][name]["sha256"]:
            raise ValueError(f"invariante configurado diverge do registro: {name}; registre a nova fonte antes de usar")
    return manifest
