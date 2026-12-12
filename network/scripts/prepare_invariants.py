#!/usr/bin/env python3
"""Prepara invariantes ERA5 e o recorte administrativo da RM Recife.

O script não baixa nada. Ele recebe localmente um ``.npz`` com os campos
estáticos ERA5 na grade 0,25 grau e a malha/composição oficiais do IBGE,
recorta a grade da aplicação e gera arquivos de entrada para
``register_invariants.py``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
LAT0, LON0, DLAT, DLON, NLAT, NLON = 30.0, -100.0, -0.25, 0.25, 241, 481


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def normalize_lon(values: np.ndarray) -> np.ndarray:
    return ((np.asarray(values, dtype=np.float64) + 180.0) % 360.0) - 180.0


def extract_shapefile(path: Path, temp_root: Path) -> Path:
    if path.suffix.lower() != ".zip":
        return path
    target = temp_root / "ibge_mesh"
    target.mkdir()
    with zipfile.ZipFile(path) as archive:
        archive.extractall(target)
    matches = sorted(target.glob("*.shp"))
    if len(matches) != 1:
        raise ValueError(f"ZIP IBGE deve conter exatamente um .shp: {matches}")
    return matches[0]


def read_rm_codes(composition: Path, rm_code: str) -> tuple[list[str], list[str]]:
    from openpyxl import load_workbook

    sheet = load_workbook(composition, read_only=True, data_only=True).worksheets[0]
    rows = sheet.iter_rows(values_only=True)
    header = next(rows)
    columns = {str(value): index for index, value in enumerate(header)}
    required = {"COD_RECMETROPOL", "SIGLA_UF", "COD_MUN", "NOME_RECMETROPOL"}
    if not required.issubset(columns):
        raise ValueError(f"composição IBGE sem colunas {sorted(required - set(columns))}")
    codes, names = [], []
    for row in rows:
        if (str(row[columns["COD_RECMETROPOL"]]).zfill(3) == rm_code
                and str(row[columns["SIGLA_UF"]]).upper() == "PE"):
            code = str(row[columns["COD_MUN"]]).split(".")[0].zfill(7)
            codes.append(code)
            names.append(str(row[columns["NOME_RECMETROPOL"]]))
    codes = sorted(set(codes))
    if not codes:
        raise ValueError(f"nenhum município encontrado para RM {rm_code}/PE")
    return codes, names[:1]


def make_geometry(mesh: Path, codes: list[str]):
    import geopandas as gpd
    from shapely.geometry import mapping
    from shapely.ops import unary_union

    frame = gpd.read_file(mesh)
    if frame.crs is None:
        raise ValueError("malha IBGE sem CRS")
    frame = frame.to_crs("EPSG:4326")
    code_col = "CD_MUN"
    if code_col not in frame.columns:
        raise ValueError(f"malha IBGE sem {code_col}")
    frame["_code"] = frame[code_col].astype(str).str.split(".").str[0].str.zfill(7)
    selected = frame[frame["_code"].isin(codes)]
    if len(selected) != len(codes):
        found = set(selected["_code"])
        raise ValueError(f"municípios ausentes na malha: {sorted(set(codes) - found)}")
    geometry = unary_union(selected.geometry.tolist())
    if geometry.is_empty or not geometry.is_valid:
        raise ValueError("união da geometria IBGE vazia ou inválida")
    return {
        "type": "Feature",
        "geometry": mapping(geometry),
        "properties": {
            "nome": "Região Metropolitana de Recife",
            "natureza": "união dos municípios do Recorte Metropolitano IBGE 2024",
            "municipios_codigos_ibge": codes,
        },
    }


def crop_static(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        lat = np.asarray(data["latitude"], dtype=np.float64)
        lon = normalize_lon(data["longitude"])
        lsm = np.asarray(data["lsm"], dtype=np.float32)
        geopotential = np.asarray(data["geopotential"], dtype=np.float32)
    if lsm.shape != (len(lat), len(lon)) or geopotential.shape != lsm.shape:
        raise ValueError("static.npz: shapes incompatíveis entre coordenadas e campos")
    target_lat = LAT0 + np.arange(NLAT) * DLAT
    target_lon = LON0 + np.arange(NLON) * DLON
    lat_index = [int(np.flatnonzero(np.isclose(lat, value, rtol=0, atol=1e-6))[0])
                 for value in target_lat]
    lon_index = [int(np.flatnonzero(np.isclose(lon, value, rtol=0, atol=1e-6))[0])
                 for value in target_lon]
    lsm = lsm[np.ix_(lat_index, lon_index)]
    geopotential = geopotential[np.ix_(lat_index, lon_index)]
    if (not np.isfinite(lsm).all() or not np.isfinite(geopotential).all()
            or (lsm < 0).any() or (lsm > 1).any()):
        raise ValueError("static.npz: LSM/orografia contém valores inválidos")
    return lsm, geopotential


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--static-npz", required=True, type=Path,
                    help="NPZ local com latitude, longitude, lsm e geopotential ERA5")
    ap.add_argument("--ibge-municipalities", required=True, type=Path,
                    help="SHP/ZIP da Malha Municipal IBGE 2024 de PE")
    ap.add_argument("--ibge-composition", required=True, type=Path,
                    help="Composicao_RM_2024.xlsx do IBGE")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--rm-code", default="030", help="COD_RECMETROPOL da RM Recife")
    args = ap.parse_args()
    for path in (args.static_npz, args.ibge_municipalities, args.ibge_composition):
        if not path.is_file():
            ap.error(f"arquivo ausente: {path}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="oaf_ibge_") as temp:
        mesh = extract_shapefile(args.ibge_municipalities, Path(temp))
        codes, _ = read_rm_codes(args.ibge_composition, args.rm_code)
        feature = make_geometry(mesh, codes)
    lsm, geopotential = crop_static(args.static_npz)
    np.save(args.out_dir / "lsm.npy", lsm.astype(np.float32))
    np.save(args.out_dir / "orography_m2_s2.npy", geopotential.astype(np.float32))
    (args.out_dir / "rmr.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": [feature],
                    "name": "rmr_ibge_2024", "crs": {"type": "name",
                    "properties": {"name": "EPSG:4326"}}},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    source_manifest = {
        "schema_version": 1,
        "grid": {"shape": [NLAT, NLON], "lat0": LAT0, "lon0": LON0,
                 "dlat": DLAT, "dlon": DLON, "crs": "EPSG:4326", "cells": "centers"},
        "rm_code": args.rm_code,
        "municipality_codes": codes,
        "inputs": {str(path.name): sha256(path) for path in
                   (args.static_npz, args.ibge_municipalities, args.ibge_composition)},
        "static_fields": {"lsm": "land_sea_mask [0,1]",
                          "geopotential": "geopotential [m2 s-2]; register with m2_s2"},
        "output_files": {name: sha256(args.out_dir / name)
                         for name in ("lsm.npy", "orography_m2_s2.npy", "rmr.geojson")},
    }
    (args.out_dir / "source_manifest.json").write_text(
        json.dumps(source_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"out_dir": str(args.out_dir), "municipalities": len(codes),
                      "shape": list(lsm.shape), "source_manifest": str(args.out_dir / "source_manifest.json")},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
