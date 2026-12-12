#!/usr/bin/env python3
"""Baixa e valida LSM/orografia ERA5 do CDS para a grade da aplicação.

As credenciais nunca são lidas do código nem impressas: o ``cdsapi`` usa a
configuração padrão do usuário (normalmente ``%USERPROFILE%/.cdsapirc``).
O download fica em diretório temporário e só os ``.npy`` validados permanecem
em ``artifacts/invariants``.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import DLAT, DLON, LAT0, LON0, NLAT, NLON, get_config
from oceanatmo.invariants import file_sha256, read_rmr_geometry, validate_field

CDS_DATASET = "reanalysis-era5-single-levels"
CDS_URL = "https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels"
G = np.float32(9.80665)


def _sha256_bytes(path: Path) -> str:
    return file_sha256(path)


def _pick_variable(ds, candidates: tuple[str, ...]):
    for name in candidates:
        if name in ds.data_vars:
            return ds[name]
    raise KeyError(f"nenhuma variável encontrada: {candidates}; disponíveis={list(ds.data_vars)}")


def _grid_field(da) -> np.ndarray:
    """Normaliza coordenadas e devolve [lat, lon] na grade registrada."""
    import xarray as xr

    if not isinstance(da, xr.DataArray):
        raise TypeError("campo CDS inválido")
    dims = {str(d).lower(): str(d) for d in da.dims}
    lat_dim = next((dims[k] for k in ("latitude", "lat") if k in dims), None)
    lon_dim = next((dims[k] for k in ("longitude", "lon") if k in dims), None)
    if lat_dim is None or lon_dim is None:
        raise ValueError(f"campo sem coordenadas latitude/longitude: {da.dims}")
    extra = [d for d in da.dims if d not in (lat_dim, lon_dim)]
    for d in extra:
        if da.sizes[d] != 1:
            raise ValueError(f"campo estático tem dimensão extra não unitária: {d}")
        da = da.isel({d: 0})
    da = da.transpose(lat_dim, lon_dim)
    lat_name = da[lat_dim].values
    lon_name = da[lon_dim].values
    if lat_name[0] < lat_name[-1]:
        da = da.sortby(lat_dim, ascending=False)
    if lon_name[0] > lon_name[-1]:
        da = da.sortby(lon_dim, ascending=True)
    values = np.asarray(da.values, dtype=np.float32)
    expected_lat = LAT0 + np.arange(NLAT, dtype=np.float64) * DLAT
    expected_lon = LON0 + np.arange(NLON, dtype=np.float64) * DLON
    lat = np.asarray(da[lat_dim].values, dtype=np.float64)
    lon = np.asarray(da[lon_dim].values, dtype=np.float64)
    if values.shape != (NLAT, NLON):
        raise ValueError(f"CDS devolveu shape {values.shape}; esperado {(NLAT, NLON)}")
    if not np.allclose(lat, expected_lat, rtol=0, atol=1e-5) or not np.allclose(lon, expected_lon, rtol=0, atol=1e-5):
        raise ValueError("coordenadas CDS não coincidem com os centros da grade da aplicação")
    return values


def _retrieve(client, target: Path) -> None:
    request = {
        "product_type": "reanalysis",
        "variable": ["land_sea_mask", "geopotential"],
        "year": ["1979"],
        "month": ["01"],
        "day": ["01"],
        "time": ["00:00"],
        "area": [LAT0, LON0, LAT0 + DLAT * (NLAT - 1), LON0 + DLON * (NLON - 1)],
        "grid": [abs(DLAT), DLON],
        "data_format": "netcdf",
        "download_format": "unarchived",
    }
    result = client.retrieve(CDS_DATASET, request)
    downloaded = result.download(str(target))
    if downloaded and Path(str(downloaded)) != target and Path(str(downloaded)).exists():
        shutil.copyfile(downloaded, target)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--env-mode", choices=["local", "cluster"], default="local")
    ap.add_argument("--replace-existing", action="store_true",
                    help="substitui os invariantes registrados somente após validação")
    args = ap.parse_args(argv)
    cfg = get_config(args.env_mode, require_data=False)
    root = cfg.paths.artifacts_root / "invariants"
    root.mkdir(parents=True, exist_ok=True)
    current_manifest = root / "manifest.json"
    if not args.replace_existing and current_manifest.exists():
        raise FileExistsError("já existem invariantes registrados; use --replace-existing após conferir o resultado")
    previous = (json.loads(current_manifest.read_text(encoding="utf-8"))
                if current_manifest.exists() else {})
    rmr_record = previous.get("files", {}).get("rmr.geojson")
    if (not rmr_record or not previous.get("administrative_definition")
            or rmr_record.get("sha256") != file_sha256(root / "rmr.geojson")):
        raise ValueError("registre antes a RMR com sua proveniência; o download CDS preserva esse registro")

    try:
        import cdsapi
        import xarray as xr
    except ImportError as exc:
        raise RuntimeError("download opcional requer cdsapi, xarray e netCDF4 no ambiente local") from exc

    with tempfile.TemporaryDirectory(prefix="oaf_cds_") as temp:
        nc = Path(temp) / "era5_static.nc"
        client = cdsapi.Client(quiet=True, verify=True)
        _retrieve(client, nc)
        with xr.open_dataset(nc, engine="netcdf4") as ds:
            lsm = _grid_field(_pick_variable(ds, ("lsm", "land_sea_mask")))
            geopotential = _grid_field(_pick_variable(ds, ("z", "geopotential", "orography")))
        lsm = lsm.astype(np.float32)
        oro = (geopotential / G).astype(np.float32)
        validate_field(lsm, "lsm")
        validate_field(oro, "orography")
        if ((lsm < 0).any() or (lsm > 1).any()):
            raise ValueError("LSM CDS fora de [0,1]")

        # Checagem antes de tocar no diretório final.
        for name, array in (("lsm.npy", lsm), ("orography.npy", oro)):
            temp_array = Path(temp) / name
            np.save(temp_array, array)
            if not np.array_equal(np.load(temp_array, allow_pickle=False), array):
                raise ValueError(f"falha de round-trip do artefato {name}")

        rmr = root / "rmr.geojson"
        if not rmr.exists():
            raise FileNotFoundError("rmr.geojson oficial precisa existir antes de registrar os invariantes")
        read_rmr_geometry(rmr)
        now = dt.date.today().isoformat()
        source_sha = _sha256_bytes(nc)
        files = {}
        for name in ("lsm.npy", "orography.npy", "rmr.geojson"):
            src = Path(temp) / name if name != "rmr.geojson" else rmr
            dst = root / name
            if name != "rmr.geojson":
                files[name] = {
                    "sha256": file_sha256(src), "input_sha256": source_sha,
                    "source_url": CDS_URL, "acquired_at": now,
                }
            else:
                files[name] = dict(rmr_record)

        manifest = {
            "schema_version": 1, "grid_confirmed": True,
            "grid": {"shape": [NLAT, NLON], "lat0": LAT0, "lon0": LON0,
                     "dlat": DLAT, "dlon": DLON, "crs": "EPSG:4326", "cells": "centers"},
            "orography_output_units": "m", "orography_input_units": "m2_s2",
            "administrative_definition": previous["administrative_definition"],
            "source_dataset": CDS_DATASET, "source_download_sha256": source_sha,
            "files": files,
        }
        if args.replace_existing:
            for name in ("lsm.npy", "orography.npy"):
                tmp = Path(temp) / name
                dst = root / name
                # Diretório temporário pode estar em outro volume no Windows.
                shutil.copyfile(tmp, dst)
        else:
            for name in ("lsm.npy", "orography.npy"):
                shutil.copyfile(Path(temp) / name, root / name)
        # Portas canônicas consumidas pelo loader/máscaras. São cópias dos
        # invariantes registrados e permanecem sem qualquer credencial ou
        # arquivo bruto do CDS.
        mask_root = cfg.paths.artifacts_root / "masks"
        mask_root.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / "lsm.npy", mask_root / "era5_lsm.npy")
        shutil.copyfile(root / "orography.npy", mask_root / "era5_orography.npy")
        current_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        source_path = root / "source_inputs_manifest.json"
        if source_path.exists():
            source_manifest = json.loads(source_path.read_text(encoding="utf-8"))
            source_manifest["inputs"] = {key: value for key, value in source_manifest["inputs"].items()
                                         if not key.startswith("cds_reanalysis-era5-single-levels_")}
            source_manifest["inputs"]["cds_reanalysis-era5-single-levels_1979-01-01_00Z_area_grid.nc"] = source_sha
            source_manifest.setdefault("output_files", {}).update(
                {name: record["sha256"] for name, record in files.items()})
            source_path.write_text(json.dumps(source_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({"dataset": CDS_DATASET, "lsm": str(root / "lsm.npy"),
                          "orography": str(root / "orography.npy"),
                          "source_download_sha256": source_sha}, ensure_ascii=False))
        print("Invariantes atualizados. Reconstrua/congele as máscaras e execute prepare_transfer antes de transferir.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
