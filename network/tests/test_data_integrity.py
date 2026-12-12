"""Regressões de integridade: somente stores sintéticos e arrays pequenos."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from config import Config, DomainConfig, Paths
from oceanatmo import normalization as normal
from oceanatmo.zarr_reader import ZarrStore, decode_cf_time


def write_array(root, name, values, *, endian="little", attrs=None, codec=None):
    root.mkdir(parents=True, exist_ok=True)
    (root / "zarr.json").write_text(json.dumps({"zarr_format": 3, "node_type": "group"}))
    folder = root / name
    folder.mkdir()
    dtype = np.asarray(values).dtype
    meta = {"zarr_format": 3, "node_type": "array", "shape": list(values.shape),
            "data_type": dtype.name, "dimension_names": [name] if values.ndim == 1 else ["y", "x"],
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": list(values.shape)}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "codecs": [{"name": "bytes", "configuration": {"endian": endian}}],
            "fill_value": 0, "attributes": attrs or {}}
    if codec:
        meta["codecs"].append({"name": codec})
    (folder / "zarr.json").write_text(json.dumps(meta))
    chunk = folder / "c"
    for _ in range(values.ndim):
        chunk /= "0"
    chunk.parent.mkdir(parents=True, exist_ok=True)
    chunk.write_bytes(values.astype(dtype.newbyteorder("<" if endian == "little" else ">" )).tobytes())


def test_cf_fractional_days_preserved_and_unsupported_calendar_rejected():
    dates = decode_cf_time(np.array([0.0, 0.5, 1.25]), "days since 2000-01-01 00:00:00")
    assert dates.tolist() == np.array(["2000-01-01T00:00:00", "2000-01-01T12:00:00",
                                       "2000-01-02T06:00:00"], dtype="datetime64[s]").tolist()
    with pytest.raises(ValueError, match="calendário"):
        decode_cf_time(np.array([1]), "days since 2000-01-01", "360_day")
    with pytest.raises(ValueError, match="subsegundo"):
        decode_cf_time(np.array([0.1]), "seconds since 2000-01-01")
    with pytest.raises(ValueError, match="units"):
        decode_cf_time(np.array([1]), "days since 2000-01-01 +03:00")


def test_reader_respects_big_endian_and_rejects_stride(tmp_path):
    values = np.arange(12, dtype=np.float32).reshape(3, 4)
    write_array(tmp_path, "field", values, endian="big")
    store = ZarrStore(tmp_path)
    assert np.array_equal(store.read("field", (slice(1, 3), slice(1, 4))), values[1:3, 1:4])
    assert np.array_equal(store.read("field", (-1, slice(None))), values[-1:])
    assert store.read("field", (slice(3, 2), slice(None))).shape == (0, 4)
    with pytest.raises(ValueError, match="step"):
        store.read("field", (slice(None, None, 2), slice(None)))
    with pytest.raises(IndexError):
        store.read("field", (3, slice(None)))


def test_reader_rejects_unknown_codec_and_cf_packing(tmp_path):
    write_array(tmp_path, "unknown", np.arange(3, dtype=np.float32), codec="blosc")
    write_array(tmp_path, "packed", np.arange(3, dtype=np.float32), attrs={"scale_factor": 0.1})
    store = ZarrStore(tmp_path)
    with pytest.raises(ValueError, match="codecs"):
        store.read("unknown", (slice(None),))
    with pytest.raises(ValueError, match="packing"):
        store.read("packed", (slice(None),))


def test_reader_rejects_missing_day_in_annual_era5(tmp_path):
    root = tmp_path / "ERA5_Zarr_2000.zarr"
    values = np.delete(np.arange(366, dtype=np.int64), 59)
    write_array(root, "time", values, attrs={"units": "days since 2000-01-01",
                                             "calendar": "proleptic_gregorian"})
    with pytest.raises(ValueError, match="diário completo"):
        _ = ZarrStore(root).dates


def test_partial_year_is_opt_in_and_must_be_contiguous(tmp_path):
    root=tmp_path/'ERA5_Zarr_2026.zarr'
    write_array(root,'time',np.arange(20,dtype=np.int64),attrs={'units':'days since 2026-01-01'})
    strict=ZarrStore(root)
    with pytest.raises(ValueError,match='diário completo'): _=strict.dates
    partial=ZarrStore(root,allow_partial_year=True)
    partial._coordinates_validated=True  # coordenadas são cobertas por outros testes
    assert len(partial.dates)==20
    assert str(partial.dates[-1])=='2026-01-20T00:00:00'


def test_reader_rejects_reversed_latitude(tmp_path):
    from config import LAT0, LON0, DLAT, DLON, NLAT, NLON, PRESSURE_LEVELS
    root = tmp_path / "ERA5_Zarr_2000.zarr"
    write_array(root, "latitude", (LAT0 + np.arange(NLAT) * DLAT)[::-1])
    write_array(root, "longitude", LON0 + np.arange(NLON) * DLON)
    write_array(root, "pressure_level", np.array(PRESSURE_LEVELS))
    with pytest.raises(ValueError, match="latitude"):
        ZarrStore(root).validate_coordinates()


class FakeStore:
    def __init__(self, year, source):
        self.year = year
        self.source = source
        self.dates = (np.arange(np.datetime64(f"{year}-01-01"),
                               np.datetime64(f"{year + 1}-01-01"), np.timedelta64(1, "D"))
                      if source == "ERA5" else
                      np.arange(np.datetime64(f"{year}-01", "M"),
                                np.datetime64(f"{year + 1}-01", "M")).astype("datetime64[D]"))

    def shape(self, name):
        return (len(self.dates), 2, 2)

    def read(self, name, selection):
        t = len(range(*selection[0].indices(len(self.dates))))
        shape = (t, 3, 2, 2) if len(selection) == 4 else (t, 2, 2)
        return np.full(shape, self.year - 2000, dtype=np.float32)

    def clear_cache(self):
        pass


class FakePool:
    def __init__(self, root, source, **kw):
        self.source = source

    def __call__(self, year):
        return FakeStore(year, self.source)


def stats_fixture(tmp_path, monkeypatch, stride=1):
    monkeypatch.setattr(normal, "StorePool", FakePool)
    monkeypatch.setattr(normal, "_SUBSAMPLE_CAP", 400)
    cfg = Config("local", Paths(tmp_path / "data", tmp_path / "runs", tmp_path / "artifacts"),
                 domain=DomainConfig(context_bbox=(30, 29.75, -100, -99.75),
                                     target_bbox=(30, 29.75, -100, -99.75)))
    inventory = cfg.paths.artifacts_root / "inventory" / "inventory.json"
    inventory.parent.mkdir(parents=True)
    inventory.write_text(json.dumps({"INVENTORY_ID": "inventory:synthetic"}))
    years = list(range(2000, 2010))
    result = normal.build_normalizer(cfg, years, year_stride=stride, seed=7)
    return cfg, years, result


def test_normalization_sampling_includes_last_training_year(tmp_path, monkeypatch):
    cfg, years, result = stats_fixture(tmp_path, monkeypatch)
    # Quotas iguais: dez anos de constantes 0..9 precisam ter mediana 4,5.
    msl_index = result.meta["contract"]["atmo_channels"].index("msl")
    assert np.allclose(result.atmo_center[:, msl_index], 4.5)
    assert result.meta["sampling"]["sampled_years_atmo"] == years
    assert result.meta["sampling"]["sampled_years_ocean"] == years
    result.validate_contract(cfg, years)
    duplicate = normal.build_normalizer(cfg, years, seed=7)
    assert duplicate.stats_id == result.stats_id


def test_normalizer_rejects_wrong_fold_and_tampered_array(tmp_path, monkeypatch):
    cfg, years, result = stats_fixture(tmp_path, monkeypatch)
    path = tmp_path / "stats.npz"
    result.save(path)
    loaded = normal.Normalizer.load(path)
    assert loaded.stats_id == result.stats_id
    with pytest.raises(ValueError, match="incompatível"):
        loaded.validate_contract(cfg, years[:-1])
    with np.load(path) as z:
        arrays = {key: z[key].copy() for key in z.files}
    arrays["atmo_center"][0, 0] += 1
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="SHA-256"):
        normal.Normalizer.load(path)


def test_subsampled_stats_require_explicit_diagnostic_override(tmp_path, monkeypatch):
    cfg, years, result = stats_fixture(tmp_path, monkeypatch, stride=2)
    with pytest.raises(ValueError, match="provisórias"):
        result.validate_contract(cfg, years)
    result.validate_contract(cfg, years, allow_provisional=True)


def test_normalizer_rejects_old_manifest():
    obj = normal.Normalizer(np.zeros((12, 25)), np.ones((12, 25)),
                            np.zeros((12, 5)), np.ones((12, 5)),
                            np.zeros(12), np.ones(12), "stats:old", {})
    with pytest.raises(ValueError, match="regenere"):
        obj.validate_integrity()
