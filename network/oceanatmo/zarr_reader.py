"""Leitor Zarr v3 otimizado para janelas espaço-temporais.

Depende apenas de ``numpy`` e ``numcodecs``. Não usa ``zarr-python`` nem
``xarray``, o que elimina o acoplamento com a versão instalada (os stores são
Zarr v3, que exige ``zarr>=3``) e torna irrelevante o ``consolidated=False``.

Duas garantias que a leitura ingênua não dá:

* ``time`` é sempre decodificado pelo atributo ``units``. Os stores ORAS5 mudam
  de ``"days since ..."`` para ``"hours since ..."`` a partir de 2019; ler o
  inteiro assumindo dias produz datas ~20 anos à frente, em silêncio.
* apenas os chunks que interceptam a janela pedida são lidos e descomprimidos,
  com cache LRU. Sem isso, um dia aleatório puxa 46 dias por variável — a
  amplificação de leitura que torna o treino inviável.
"""
from __future__ import annotations

import json
import math
import os
import re
from collections import OrderedDict
from datetime import datetime

import numpy as np

try:
    import numcodecs
    _ZSTD = numcodecs.Zstd()
except Exception as exc:                                    # pragma: no cover
    raise ImportError("numcodecs é necessário para ler os stores Zarr v3") from exc

_UNITS_RE = re.compile(r"^(\w+)\s+since\s+(\d{4})-(\d{2})-(\d{2})"
                       r"(?:[ T](\d{2}):(\d{2}):(\d{2}))?$")
_STEP_SECONDS = {"days": 86400, "hours": 3600, "minutes": 60, "seconds": 1}


def decode_cf_time(values: np.ndarray, units: str,
                   calendar: str = "standard") -> np.ndarray:
    """Decodifica CF sem truncar frações; codificações não suportadas falham.

    A precisão mínima é um segundo. Calendários artificiais e timestamps com
    timezone explícito exigem outro decoder, não uma conversão silenciosa.
    """
    if calendar not in {"standard", "gregorian", "proleptic_gregorian"}:
        raise ValueError(f"calendário CF não suportado: {calendar!r}")
    m = _UNITS_RE.match(units.strip())
    if not m:
        raise ValueError(f"units de tempo não reconhecido: {units!r}")
    step = m.group(1).lower()
    if step not in _STEP_SECONDS:
        raise ValueError(f"unidade de tempo não suportada: {step!r} (em {units!r})")
    base = datetime(int(m.group(2)), int(m.group(3)), int(m.group(4)),
                    int(m.group(5) or 0), int(m.group(6) or 0), int(m.group(7) or 0))
    seconds = np.asarray(values, np.float64) * _STEP_SECONDS[step]
    if not np.isfinite(seconds).all():
        raise ValueError("tempo CF contém NaN/Inf")
    if not np.allclose(seconds, np.rint(seconds), rtol=0, atol=1e-6):
        raise ValueError("tempo CF com precisão subsegundo não suportada")
    if np.any(np.abs(seconds) >= np.iinfo(np.int64).max):
        raise ValueError("tempo CF excede intervalo int64")
    if calendar != "proleptic_gregorian" and base.year < 1583:
        raise ValueError("calendário gregoriano misto anterior a 1583 não suportado")
    return np.datetime64(base, "s") + np.rint(seconds).astype("timedelta64[s]")


class ZarrStore:
    """Um store anual ``<DATASET>_Zarr_<ano>.zarr`` com cache de chunks."""

    def __init__(self, path: str | os.PathLike, cache_bytes: int = 1_000_000_000,
                 allow_partial_year: bool = False):
        self.path = str(path)
        self.name = os.path.basename(self.path)
        self._meta: dict[str, dict] = {}
        self._cache: "OrderedDict[tuple, np.ndarray]" = OrderedDict()
        self._cache_bytes = 0
        self._cache_limit = int(cache_bytes)
        self._dates: np.ndarray | None = None
        self._validated: set[str] = set()
        self._coordinates_validated = False
        self.allow_partial_year = allow_partial_year
        with open(os.path.join(self.path, "zarr.json"), "rb") as fh:
            self.group = json.load(fh)
        self.attrs: dict = self.group.get("attributes", {})
        if self.group.get("zarr_format") != 3 or self.group.get("node_type") != "group":
            raise ValueError(f"{self.name}: esperado grupo Zarr v3")
        # Metadados locais são a fonte; consolidado pode estar desatualizado.

    # ------------------------------------------------------------------ metadados
    def meta(self, var: str) -> dict:
        if var not in self._meta:
            with open(os.path.join(self.path, var, "zarr.json"), "rb") as fh:
                self._meta[var] = json.load(fh)
        if var not in self._validated:
            self._validate_meta(var, self._meta[var])
            self._validated.add(var)
        return self._meta[var]

    def _validate_meta(self, var: str, meta: dict) -> None:
        prefix = f"{self.name}/{var}"
        if meta.get("zarr_format") != 3 or meta.get("node_type") != "array":
            raise ValueError(f"{prefix}: esperado array Zarr v3")
        if meta.get("chunk_grid", {}).get("name") != "regular":
            raise ValueError(f"{prefix}: apenas chunk_grid regular é suportado")
        key = meta.get("chunk_key_encoding", {})
        if key.get("name") != "default" or key.get("configuration", {}).get("separator", "/") != "/":
            raise ValueError(f"{prefix}: chunk_key_encoding não suportado")
        names = [c.get("name") for c in meta.get("codecs", [])]
        if names not in (["bytes"], ["bytes", "zstd"]):
            raise ValueError(f"{prefix}: codecs não suportados: {names}")
        endian = meta["codecs"][0].get("configuration", {}).get("endian", "little")
        if endian not in {"little", "big"}:
            raise ValueError(f"{prefix}: endian inválido: {endian}")
        dtype = np.dtype(meta["data_type"])
        if dtype.kind not in "biuf":
            raise ValueError(f"{prefix}: dtype não suportado: {dtype}")
        if meta.get("storage_transformers"):
            raise ValueError(f"{prefix}: storage_transformers não suportados")
        attrs = meta.get("attributes", {})
        if any(k in attrs for k in ("scale_factor", "add_offset", "missing_value", "_Unsigned")):
            raise ValueError(f"{prefix}: packing CF exige decodificação não implementada")
        shape = meta.get("shape", [])
        chunks = meta["chunk_grid"]["configuration"]["chunk_shape"]
        dims = meta.get("dimension_names")
        if (not shape or len(shape) != len(chunks) or any(n <= 0 for n in shape + chunks)
                or dims is None or len(dims) != len(shape)):
            raise ValueError(f"{prefix}: shape/chunks/dimension_names inválidos")
        if re.fullmatch(r"(ERA5|ORAS5)_Zarr_\d{4}\.zarr", self.name):
            from config import SURFACE_VARS, LEVEL_VARS, OCEAN_CHANNELS
            if var in SURFACE_VARS or var in OCEAN_CHANNELS:
                expected_dims = ["time", "latitude", "longitude"]
            elif var in LEVEL_VARS:
                expected_dims = ["time", "pressure_level", "latitude", "longitude"]
            elif var in {"time", "latitude", "longitude", "pressure_level"}:
                expected_dims = [var]
            else:
                expected_dims = None
            if expected_dims is not None and dims != expected_dims:
                raise ValueError(f"{prefix}: ordem das dimensões {dims} difere de {expected_dims}")

    def validate_coordinates(self) -> None:
        """Verifica os pequenos arrays de coordenadas, sem ler campos físicos."""
        if self._coordinates_validated:
            return
        from config import LAT0, LON0, DLAT, DLON, NLAT, NLON, PRESSURE_LEVELS
        available = self.variables()
        expected = {
            "latitude": LAT0 + np.arange(NLAT) * DLAT,
            "longitude": LON0 + np.arange(NLON) * DLON,
        }
        if self.name.startswith("ERA5_"):
            expected["pressure_level"] = np.asarray(PRESSURE_LEVELS)
        for name, target in expected.items():
            if name not in available:
                raise ValueError(f"{self.name}: coordenada ausente: {name}")
            values = self.read(name, (slice(None),))
            if values.shape != target.shape or not np.allclose(values, target, rtol=0, atol=1e-6):
                raise ValueError(f"{self.name}: valores/ordem da coordenada {name} divergem do contrato")
        self._coordinates_validated = True

    def shape(self, var: str) -> tuple[int, ...]:
        return tuple(self.meta(var)["shape"])

    def variables(self) -> list[str]:
        return sorted(e.name for e in os.scandir(self.path)
                      if e.is_dir() and os.path.exists(os.path.join(e.path, "zarr.json")))

    @property
    def dates(self) -> np.ndarray:
        """Eixo temporal decodificado por ``units`` (nunca por posição)."""
        if self._dates is None:
            meta = self.meta("time")
            raw = self.read("time", (slice(None),))
            attrs = meta["attributes"]
            dates = decode_cf_time(raw, attrs["units"], attrs.get("calendar", "standard"))
            if dates.ndim != 1 or len(dates) == 0 or not (dates[1:] > dates[:-1]).all():
                raise ValueError(f"{self.name}: tempo vazio, repetido ou fora de ordem")
            match = re.fullmatch(r"(ERA5|ORAS5)_Zarr_(\d{4})\.zarr", self.name)
            if match:
                kind, year = match.group(1), int(match.group(2))
                start = np.datetime64(f"{year}-01-01")
                stop = np.datetime64(f"{year + 1}-01-01")
                if kind == "ERA5":
                    expected = np.arange(start, stop, np.timedelta64(1, "D")).astype("datetime64[s]")
                    if self.allow_partial_year:
                        expected = expected[:len(dates)]
                    if not np.array_equal(dates, expected):
                        raise ValueError(f"{self.name}: esperado eixo diário completo, sem lacunas, às 00:00")
                else:
                    expected = np.arange(start.astype("datetime64[M]"), stop.astype("datetime64[M]"))
                    if self.allow_partial_year:
                        expected = expected[:len(dates)]
                    if not np.array_equal(dates.astype("datetime64[M]"), expected):
                        raise ValueError(f"{self.name}: esperado um passo por mês, janeiro a dezembro")
                self.validate_coordinates()
            self._dates = dates
        return self._dates

    # ------------------------------------------------------------------ leitura
    def _chunk(self, var: str, meta: dict, index: tuple[int, ...]) -> np.ndarray | None:
        key = (var, index)
        hit = self._cache.get(key)
        if hit is not None:
            self._cache.move_to_end(key)
            return hit
        path = os.path.join(self.path, var, "c", *map(str, index))
        if not os.path.exists(path):
            return None            # chunk 100% fill_value: bloco continental não gravado
        with open(path, "rb") as fh:
            raw = fh.read()
        if any(c["name"] == "zstd" for c in meta["codecs"]):
            raw = _ZSTD.decode(raw)
        cshape = tuple(meta["chunk_grid"]["configuration"]["chunk_shape"])
        endian = meta["codecs"][0].get("configuration", {}).get("endian", "little")
        dtype = np.dtype(meta["data_type"]).newbyteorder("<" if endian == "little" else ">")
        expected_bytes = math.prod(cshape) * dtype.itemsize
        if len(raw) != expected_bytes:
            raise ValueError(f"{self.name}/{var}: chunk {index} possui {len(raw)} bytes, esperado {expected_bytes}")
        arr = np.frombuffer(raw, dtype=dtype).reshape(cshape)
        self._cache[key] = arr
        self._cache_bytes += arr.nbytes
        while self._cache_bytes > self._cache_limit and len(self._cache) > 1:
            _, old = self._cache.popitem(last=False)
            self._cache_bytes -= old.nbytes
        return arr

    def read(self, var: str, selection: tuple) -> np.ndarray:
        """Lê uma janela retangular tocando apenas os chunks necessários."""
        meta = self.meta(var)
        shape = tuple(meta["shape"])
        cshape = tuple(meta["chunk_grid"]["configuration"]["chunk_shape"])
        dtype = np.dtype(meta["data_type"])
        fill_raw = meta.get("fill_value")
        fill = (np.nan if isinstance(fill_raw, str) and fill_raw.lower() == "nan"
                else (0 if fill_raw is None else fill_raw))

        sel = []
        if len(selection) > len(shape):
            raise IndexError("seleção tem mais eixos que o array")
        for axis, item in enumerate(selection):
            if isinstance(item, slice):
                start, stop, step = item.indices(shape[axis])
                if step != 1:
                    raise ValueError("reader suporta apenas slice.step=1")
                sel.append(slice(start, max(start, stop)))
            else:
                if not isinstance(item, (int, np.integer)):
                    raise TypeError("seleção deve conter slices ou índices inteiros")
                index = int(item) + (shape[axis] if int(item) < 0 else 0)
                if not 0 <= index < shape[axis]:
                    raise IndexError(f"índice {item} fora do eixo {axis}")
                sel.append(slice(index, index + 1))
        while len(sel) < len(shape):
            sel.append(slice(0, shape[len(sel)]))
        sel = tuple(sel)

        out = np.full(tuple(s.stop - s.start for s in sel), fill, dtype=dtype)
        if out.size == 0:
            return out
        grids = [range(s.start // c, (s.stop - 1) // c + 1) for s, c in zip(sel, cshape)]

        def walk(axis: int, index: list[int]) -> None:
            if axis == len(grids):
                block = self._chunk(var, meta, tuple(index))
                if block is None:
                    return
                src, dst = [], []
                for k, i in enumerate(index):
                    lo = max(sel[k].start, i * cshape[k])
                    hi = min(sel[k].stop, (i + 1) * cshape[k])
                    src.append(slice(lo - i * cshape[k], hi - i * cshape[k]))
                    dst.append(slice(lo - sel[k].start, hi - sel[k].start))
                out[tuple(dst)] = block[tuple(src)]
                return
            for i in grids[axis]:
                walk(axis + 1, index + [i])

        walk(0, [])
        return out

    def clear_cache(self) -> None:
        self._cache.clear()
        self._cache_bytes = 0


class StorePool:
    """Mantém no máximo ``max_open`` stores vivos (um handle por worker)."""

    def __init__(self, root: str | os.PathLike, prefix: str,
                 max_open: int = 3, cache_bytes: int = 1_000_000_000,
                 allow_partial_year: bool = False):
        self.root, self.prefix = str(root), prefix
        self.max_open, self.cache_bytes = max_open, cache_bytes
        self.allow_partial_year = allow_partial_year
        self._open: "OrderedDict[int, ZarrStore]" = OrderedDict()

    def __call__(self, year: int) -> ZarrStore:
        store = self._open.get(year)
        if store is not None:
            self._open.move_to_end(year)
            return store
        store = ZarrStore(os.path.join(self.root, f"{self.prefix}_Zarr_{year}.zarr"),
                          cache_bytes=self.cache_bytes, allow_partial_year=self.allow_partial_year)
        self._open[year] = store
        while len(self._open) > self.max_open:
            _, old = self._open.popitem(last=False)
            old.clear_cache()
        return store

    def available_years(self) -> list[int]:
        pat = re.compile(rf"^{re.escape(self.prefix)}_Zarr_(\d{{4}})\.zarr$")
        years = []
        for entry in os.scandir(self.root):
            m = pat.match(entry.name)
            if m and entry.is_dir():
                years.append(int(m.group(1)))
        return sorted(years)

    def close(self) -> None:
        for store in self._open.values():
            store.clear_cache()
        self._open.clear()
