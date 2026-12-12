"""Estatísticas de normalização — calculadas **somente** no treino de cada dobra.

Escala robusta (mediana / IQR) por canal e por mês do ano. Robusta e não
média/desvio porque a cauda de ``slhf`` e ``sshf`` (jatos de gap wind no Golfo
de Tehuantepec, surtos de ar frio na Corrente do Golfo) passa de 400 W/m² em
~0,1% dos valores e domina um z-score ingênuo.

Transformações antes da padronização:

* ``tp``   -> ``log1p(mm/dia)``
* ``cape`` -> ``log1p(max(x,0))``
* demais canais -> identidade

O arquivo gerado carrega o ``STATS_ID``, que depende do split e do inventário.
Estatísticas calculadas com outro período **não podem** ser reaproveitadas.
"""
from __future__ import annotations

import hashlib
import json
import calendar
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .zarr_reader import StorePool

_SUBSAMPLE_PER_CELL = 3000          # amostra por (mês, canal) para os quantis
_SUBSAMPLE_CAP = 400_000
STATS_SCHEMA_VERSION = 2
_ARRAY_NAMES = ("atmo_center", "atmo_scale", "ocean_center", "ocean_scale",
                "target_center", "target_scale")


def _array_sha256(array: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(str(array.dtype).encode())
    h.update(str(array.shape).encode())
    h.update(np.ascontiguousarray(array).tobytes())
    return h.hexdigest()


def _identity(meta: dict) -> str:
    return "stats:" + hashlib.sha256(json.dumps(
        meta, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def _contract(cfg, years: list[int]) -> dict:
    from config import ATMO_CHANNELS, OCEAN_CHANNELS, PRESSURE_LEVELS
    inventory_path = cfg.paths.artifacts_root / "inventory" / "inventory.json"
    inventory = json.loads(inventory_path.read_text(encoding="utf-8")) if inventory_path.exists() else {}
    return {
        "requested_train_years": sorted(set(int(y) for y in years)),
        "atmo_channels": list(ATMO_CHANNELS), "ocean_channels": list(OCEAN_CHANNELS),
        "pressure_levels_hpa": list(PRESSURE_LEVELS),
        "context_bbox": list(cfg.domain.context_bbox),
        "target_bbox": list(cfg.domain.target_bbox),
        "transforms": {"tp": "log1p(max(m,0)*1000)",
                       "cape": "log1p(max(x,0))", "others": "identity",
                       "missing": "zero_after_standardization"},
        "scale": "monthly_channel_median_and_max(IQR/1.349,1e-6)",
        "inventory_id": inventory.get("INVENTORY_ID", "inventory:missing"),
    }


@dataclass
class Normalizer:
    """Centro e escala por canal e mês do ano (índice 0 = janeiro)."""
    atmo_center: np.ndarray          # [12, C_atm]
    atmo_scale: np.ndarray           # [12, C_atm]
    ocean_center: np.ndarray         # [12, C_ocn]
    ocean_scale: np.ndarray          # [12, C_ocn]
    target_center: np.ndarray        # [12]
    target_scale: np.ndarray         # [12]
    stats_id: str
    meta: dict

    # ---------------------------------------------------------------- transformações
    @staticmethod
    def pre_transform_atmo(x: np.ndarray, channels: list[str]) -> np.ndarray:
        """Aplica log1p onde a distribuição exige, in-place sobre uma cópia."""
        out = x.copy()
        for i, name in enumerate(channels):
            if name == "tp":
                out[..., i, :, :] = np.log1p(np.maximum(out[..., i, :, :], 0.0) * 1000.0)
            elif name == "cape":
                out[..., i, :, :] = np.log1p(np.maximum(out[..., i, :, :], 0.0))
        return out

    def apply_atmo(self, x: np.ndarray, month: int) -> np.ndarray:
        c = self.atmo_center[month - 1][:, None, None]
        s = self.atmo_scale[month - 1][:, None, None]
        return np.nan_to_num((x - c) / s, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    def apply_ocean(self, x: np.ndarray, months: np.ndarray) -> np.ndarray:
        """``x`` é [T, C, H, W]; ``months`` tem um mês (1..12) por passo."""
        out = np.empty_like(x, dtype=np.float32)
        for t, m in enumerate(months):
            c = self.ocean_center[int(m) - 1][:, None, None]
            s = self.ocean_scale[int(m) - 1][:, None, None]
            out[t] = np.nan_to_num((x[t] - c) / s, nan=0.0, posinf=0.0, neginf=0.0)
        return out

    # ---------------------------------------------------------------- io
    def validate_integrity(self) -> None:
        """Recalcula hashes; STATS_ID armazenado não é aceito como prova sozinho."""
        if self.meta.get("schema_version") != STATS_SCHEMA_VERSION:
            raise ValueError("normalização antiga/sem contrato v2; regenere com build_stats.py")
        for name in _ARRAY_NAMES:
            array = getattr(self, name)
            if not np.isfinite(array).all() or ("scale" in name and not (array > 0).all()):
                raise ValueError(f"normalização inválida: {name} contém valores inválidos")
            if self.meta.get("array_sha256", {}).get(name) != _array_sha256(array):
                raise ValueError(f"normalização corrompida: SHA-256 de {name} diverge")
        contract = self.meta.get("contract", {})
        shapes = {"atmo_center": (12, len(contract.get("atmo_channels", []))),
                  "atmo_scale": (12, len(contract.get("atmo_channels", []))),
                  "ocean_center": (12, len(contract.get("ocean_channels", []))),
                  "ocean_scale": (12, len(contract.get("ocean_channels", []))),
                  "target_center": (12,), "target_scale": (12,)}
        for name, expected in shapes.items():
            if getattr(self, name).shape != expected:
                raise ValueError(f"normalização: shape de {name} diverge do contrato")
        if self.stats_id != _identity(self.meta):
            raise ValueError("normalização corrompida: STATS_ID diverge do manifesto")

    def validate_contract(self, cfg, years: list[int], *,
                          allow_provisional: bool = False) -> None:
        """Exige mesma dobra, domínio, canais, transformações e inventário."""
        self.validate_integrity()
        expected = _contract(cfg, years)
        if self.meta.get("contract") != expected:
            actual = self.meta.get("contract", {})
            changed = [key for key in expected if actual.get(key) != expected[key]]
            raise ValueError(f"contrato de normalização incompatível: {changed}; regenere as estatísticas")
        stride = self.meta.get("year_stride")
        if not isinstance(stride, int) or stride < 1:
            raise ValueError("year_stride inválido no contrato de normalização")
        selected = expected["requested_train_years"][::stride]
        if self.meta.get("train_years") != selected:
            raise ValueError("anos amostrados divergem do contrato de normalização")
        if not allow_provisional and (stride != 1 or self.meta.get("provisional", True)):
            raise ValueError("estatísticas provisórias não podem ser usadas no treino final; "
                             "gere com todos os anos e inventário, ou habilite diagnóstico explicitamente")

    def save(self, path: Path) -> None:
        self.validate_integrity()
        # ver nota em masks._atomic_save_npz: o temporário precisa terminar em .npz
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez(tmp, atmo_center=self.atmo_center, atmo_scale=self.atmo_scale,
                 ocean_center=self.ocean_center, ocean_scale=self.ocean_scale,
                 target_center=self.target_center, target_scale=self.target_scale,
                 stats_id=np.array(self.stats_id), meta=np.array(json.dumps(self.meta)))
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "Normalizer":
        with np.load(path, allow_pickle=False) as z:
            result = cls(atmo_center=z["atmo_center"], atmo_scale=z["atmo_scale"],
                         ocean_center=z["ocean_center"], ocean_scale=z["ocean_scale"],
                         target_center=z["target_center"], target_scale=z["target_scale"],
                         stats_id=str(z["stats_id"]), meta=json.loads(str(z["meta"])))
        result.validate_integrity()
        return result


def load_matching_normalizer(preferred: Path, expected_stats_id: str | None = None
                             ) -> tuple[Path, Normalizer]:
    """Seleciona o arquivo de estatísticas pelo STATS_ID do checkpoint."""
    candidates = ([preferred] if preferred.exists() else []) + [
        path for path in sorted(preferred.parent.glob("norm_stats*.npz")) if path != preferred]
    matches: list[tuple[Path, Normalizer]] = []
    errors = []
    for path in candidates:
        try:
            normalizer = Normalizer.load(path)
        except (ValueError, KeyError, OSError) as exc:
            errors.append(f"{path.name}: {exc}")
            continue
        if expected_stats_id is None or normalizer.stats_id == expected_stats_id:
            matches.append((path, normalizer))
    if not matches:
        suffix = f" com STATS_ID={expected_stats_id}" if expected_stats_id else ""
        raise FileNotFoundError(f"normalização não encontrada em {preferred.parent}{suffix}; "
                                + "; ".join(errors))
    if expected_stats_id is None and len(matches) > 1:
        raise RuntimeError("há múltiplos norm_stats; informe --stats explicitamente")
    return matches[0]


def _robust(values: np.ndarray) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0, 1.0
    q1, med, q3 = np.percentile(finite, [25, 50, 75])
    return float(med), max(float(q3 - q1) / 1.349, 1e-6)


def build_normalizer(cfg, train_years: list[int], year_stride: int = 1,
                     seed: int = 0) -> Normalizer:
    """Varre os anos de treino da dobra e devolve o normalizador.

    ``year_stride`` acelera a construção amostrando anos; o padrão 1 usa todos.
    A amostragem de quantis é determinística dada a ``seed``.
    """
    from config import (ATMO_CHANNELS, OCEAN_CHANNELS, SURFACE_VARS, LEVEL_VARS,
                        PRESSURE_LEVELS)

    if not train_years or not isinstance(year_stride, int) or year_stride < 1:
        raise ValueError("train_years não pode ser vazio; year_stride deve ser inteiro >= 1")
    requested_years = sorted(set(int(y) for y in train_years))
    rng = np.random.default_rng(seed)
    ca, cb, cc, cd = cfg.domain.context_index()
    ta, tb, tc, td = cfg.domain.target_index()
    era = StorePool(cfg.paths.data_root, "ERA5", max_open=1, cache_bytes=cfg.data.cache_bytes)
    ora = StorePool(cfg.paths.data_root, "ORAS5", max_open=1, cache_bytes=50_000_000)

    n_atm, n_ocn = len(ATMO_CHANNELS), len(OCEAN_CHANNELS)
    atm_pool: dict[tuple[int, int], list[np.ndarray]] = {}
    ocn_pool: dict[tuple[int, int], list[np.ndarray]] = {}
    tgt_pool: dict[int, list[np.ndarray]] = {}
    years = requested_years[::year_stride]
    # Orçamento dividido ANTES da varredura. O primeiro ano nunca pode consumir
    # o reservatório dos demais; todos os dias e anos têm uma cota determinística.
    if len(years) * 31 > _SUBSAMPLE_CAP:
        raise ValueError("orçamento insuficiente para representar todos os dias/anos")
    yearly_quotas = [(_SUBSAMPLE_CAP // len(years)) + (i < _SUBSAMPLE_CAP % len(years))
                     for i in range(len(years))]
    sampled_years_atmo: list[int] = []
    sampled_years_ocean: list[int] = []

    def _push(pool, key, values, quota):
        bag = pool.setdefault(key, [])
        finite = values[np.isfinite(values)]
        if finite.size:
            take = min(finite.size, _SUBSAMPLE_PER_CELL, quota)
            bag.append(rng.choice(finite, size=take, replace=False))

    for year, yearly_quota in zip(years, yearly_quotas):
        print(f"[stats] ano {year} ({len(sampled_years_atmo) + 1}/{len(years)})", flush=True)
        store = era(year)
        months = (store.dates.astype("datetime64[M]").astype(int) % 12).astype(int)
        day_in_month = (store.dates.astype("datetime64[D]")
                        - store.dates.astype("datetime64[M]")).astype(int)
        n_days = store.shape("tp")[0]
        for lo in range(0, n_days, cfg.data.chunk_days):
            hi = min(lo + cfg.data.chunk_days, n_days)
            ts, ys, xs = slice(lo, hi), slice(ca, cb + 1), slice(cc, cd + 1)
            block = np.empty((hi - lo, n_atm, cb - ca + 1, cd - cc + 1), np.float32)
            for k, name in enumerate(SURFACE_VARS):
                block[:, k] = store.read(name, (ts, ys, xs))
            k = len(SURFACE_VARS)
            for name in LEVEL_VARS:
                levels = store.read(name, (ts, slice(0, len(PRESSURE_LEVELS)), ys, xs))
                for p in range(len(PRESSURE_LEVELS)):
                    block[:, k] = levels[:, p]
                    k += 1
            block = Normalizer.pre_transform_atmo(block, ATMO_CHANNELS)
            target = np.log1p(np.maximum(
                store.read("tp", (ts, slice(ta, tb + 1), slice(tc, td + 1))), 0.0) * 1000.0)
            for t in range(hi - lo):
                m = int(months[lo + t])
                n_days_month = calendar.monthrange(year, m + 1)[1]
                quota = (yearly_quota // n_days_month
                         + (int(day_in_month[lo + t]) < yearly_quota % n_days_month))
                for c in range(n_atm):
                    _push(atm_pool, (m, c), block[t, c].ravel(), quota)
                _push(tgt_pool, m, target[t].ravel(), quota)
        sampled_years_atmo.append(year)
        store.clear_cache()

        so = ora(year)
        omonths = (so.dates.astype("datetime64[M]").astype(int) % 12).astype(int)
        for c, name in enumerate(OCEAN_CHANNELS):
            arr = so.read(name, (slice(None), slice(ca, cb + 1), slice(cc, cd + 1)))
            for t in range(arr.shape[0]):
                _push(ocn_pool, (int(omonths[t]), c), arr[t].ravel(), yearly_quota)
        sampled_years_ocean.append(year)
        so.clear_cache()

    atmo_center = np.zeros((12, n_atm)); atmo_scale = np.ones((12, n_atm))
    ocean_center = np.zeros((12, n_ocn)); ocean_scale = np.ones((12, n_ocn))
    target_center = np.zeros(12); target_scale = np.ones(12)
    for (m, c), bag in atm_pool.items():
        if bag:
            atmo_center[m, c], atmo_scale[m, c] = _robust(np.concatenate(bag))
    for (m, c), bag in ocn_pool.items():
        if bag:
            ocean_center[m, c], ocean_scale[m, c] = _robust(np.concatenate(bag))
    for m, bag in tgt_pool.items():
        if bag:
            target_center[m], target_scale[m] = _robust(np.concatenate(bag))

    contract = _contract(cfg, requested_years)
    meta = {"schema_version": STATS_SCHEMA_VERSION, "contract": contract,
            "train_years": years, "year_stride": year_stride, "seed": seed,
            "provisional": year_stride != 1 or contract["inventory_id"] == "inventory:missing",
            "sampling": {"method": "equal_year_quota_then_daily_stratification",
                         "max_per_month_channel": _SUBSAMPLE_CAP,
                         "max_per_daily_field": _SUBSAMPLE_PER_CELL,
                         "sampled_years_atmo": sampled_years_atmo,
                         "sampled_years_ocean": sampled_years_ocean}}
    array_hashes = {}
    for name, array in {
        "atmo_center": atmo_center, "atmo_scale": atmo_scale,
        "ocean_center": ocean_center, "ocean_scale": ocean_scale,
        "target_center": target_center, "target_scale": target_scale,
    }.items():
        array_hashes[name] = _array_sha256(array)
    meta["array_sha256"] = array_hashes
    stats_id = _identity(meta)
    return Normalizer(atmo_center, atmo_scale, ocean_center, ocean_scale,
                      target_center, target_scale, stats_id, meta)
