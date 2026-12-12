"""Dataset, catálogo causal e sampler alinhado aos chunks.

Contrato temporal (fixado e testado em ``tests/``):

* a emissão é o dia civil ``D`` (``t0``);
* **todas** as entradas atmosféricas terminam em ``D-1``;
* ``D0`` é a chuva acumulada em ``[D, D+1)``, logo D0 já é previsão de 24 h;
* ``D+k`` cobre ``[D+k, D+k+1)`` para ``k = 0..8``;
* o ORAS5 só entra com meses **inteiramente encerrados antes de D** — a regra
  é pelo fim do mês, não pelo timestamp do dia 15/16, que liberaria a média do
  próprio mês no dia 31 dos meses de 31 dias (sete dias por ano de vazamento).

Janelas atravessam a virada do ano: a leitura é despachada por store anual e
concatenada, sem perder nem repetir datas.
"""
from __future__ import annotations

import bisect
import calendar
import datetime as dt
from dataclasses import dataclass, field

import numpy as np

try:
    import torch
    from torch.utils.data import Dataset, Sampler
    _HAS_TORCH = True
except Exception:                                            # permite uso sem torch
    _HAS_TORCH = False

    class Dataset:  # type: ignore
        pass

    class Sampler:  # type: ignore
        def __init__(self, *a, **k):
            pass

from .zarr_reader import StorePool
from .normalization import Normalizer
from .masks import EvaluationMasks


BASE_STATIC_CHANNEL_NAMES = (
    "latitude", "longitude", "cos_latitude", "land_fraction",
    "ocean_input_valid", "distance_to_land",
)


def static_channel_names(cfg) -> tuple[str, ...]:
    """Contrato ordenado dos invariantes que entram no modelo.

    O stack-base tem seis canais. A orografia ERA5 é um sétimo canal opcional;
    a presença do arquivo, e não um número fixo espalhado pelo código, decide
    a arquitetura e fica gravada no checkpoint.
    """
    from config import configured_orography_file
    names = list(BASE_STATIC_CHANNEL_NAMES)
    if configured_orography_file(cfg.paths).exists():
        names.append("orography")
    return tuple(names)


# --------------------------------------------------------------------------- eixo temporal
class DayAxis:
    """Mapa contínuo entre datas e índices, atravessando stores anuais."""

    def __init__(self, pool: StorePool, first_year: int, last_year: int):
        self.pool = pool
        self.years = [y for y in pool.available_years() if first_year <= y <= last_year]
        if not self.years:
            raise FileNotFoundError("nenhum ano disponível no intervalo pedido")
        if self.years != list(range(self.years[0], self.years[-1] + 1)):
            raise ValueError("eixo ERA5 tem anos ausentes; datas não podem ser interpoladas")
        self.n_days, self.offsets, self.start_dates = [], [], []
        acc = 0
        for year in self.years:
            store = pool(year)
            dates = store.dates
            days = dates.astype("datetime64[D]")
            if not len(days) or (len(days) > 1 and not np.all(np.diff(days) == np.timedelta64(1, "D"))):
                raise ValueError(f"ERA5 {year}: datas diárias ausentes ou duplicadas")
            if self.start_dates and days[0] != self.start_dates[-1] + np.timedelta64(self.n_days[-1], "D"):
                raise ValueError(f"descontinuidade temporal antes de ERA5 {year}")
            self.n_days.append(len(dates))
            self.offsets.append(acc)
            self.start_dates.append(dates[0].astype("datetime64[D]"))
            acc += len(dates)
            store.clear_cache()
        self.total = acc
        self.first_date = self.start_dates[0]

    def date(self, g: int) -> np.datetime64:
        return self.first_date + np.timedelta64(int(g), "D")

    def index(self, date: np.datetime64) -> int:
        return int((date.astype("datetime64[D]") - self.first_date) / np.timedelta64(1, "D"))

    def locate(self, g: int) -> tuple[int, int]:
        """(ano, índice dentro do store) para um índice global."""
        if not 0 <= g < self.total:
            raise IndexError(f"índice diário fora do eixo: {g}")
        k = bisect.bisect_right(self.offsets, g) - 1
        return self.years[k], g - self.offsets[k]

    def read_range(self, var: str, g0: int, g1: int, ys: slice, xs: slice,
                   level: slice | None = None) -> np.ndarray:
        """Lê ``[g0, g1)`` concatenando os stores anuais necessários."""
        if g0 < 0 or g1 > self.total or g1 <= g0:
            raise IndexError(f"janela fora do eixo: [{g0}, {g1}) de {self.total}")
        parts, g = [], g0
        while g < g1:
            year, local = self.locate(g)
            k = self.years.index(year)
            take = min(g1 - g, self.n_days[k] - local)
            sel: tuple = (slice(local, local + take),)
            if level is not None:
                sel += (level,)
            sel += (ys, xs)
            parts.append(self.pool(year).read(var, sel))
            g += take
        return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)


# --------------------------------------------------------------------------- catálogo
@dataclass
class SampleCatalog:
    """Datas de emissão válidas para um conjunto de anos, com embargo."""
    issues: list[int] = field(default_factory=list)      # índices globais de t0
    dates: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.issues)


def build_catalog(axis: DayAxis, years: range | list[int], cfg,
                  embargo_days: int = 0) -> SampleCatalog:
    if not years or sorted(set(years)) != list(range(min(years), max(years) + 1)):
        raise ValueError("catálogo exige anos consecutivos e não vazios")
    if embargo_days < 0:
        raise ValueError("embargo deve ser não negativo")
    lo_year, hi_year = min(years), max(years)
    first = axis.index(np.datetime64(f"{lo_year}-01-01"))
    last = axis.index(np.datetime64(f"{hi_year}-12-31"))
    need_back = max(cfg.data.slow_days, cfg.data.history_days)
    need_fwd = max(cfg.data.lead_days)
    lo = max(first + embargo_days, need_back)
    # O maior lead precisa permanecer dentro do próprio split. Sem isto, uma
    # emissão no fim do treino leria como rótulo o começo da validação.
    hi = min(last - max(embargo_days, need_fwd), axis.total - 1 - need_fwd)
    issues = list(range(lo, hi + 1))
    return SampleCatalog(issues=issues,
                         dates=[str(axis.date(g)) for g in issues])


def previous_complete_months(issue: np.datetime64, count: int,
                             extra_lag_months: int = 0) -> list[tuple[int, int]]:
    """Últimos ``count`` meses cujo **fim** é estritamente anterior a ``issue``."""
    if count < 1 or extra_lag_months < 0:
        raise ValueError("count deve ser positivo e extra_lag_months não negativo")
    d = issue.astype("datetime64[D]").astype(dt.date)
    year, month = d.year, d.month
    # o mês corrente nunca entra; recua mais `extra_lag_months` por disponibilidade
    for _ in range(1 + extra_lag_months):
        month -= 1
        if month == 0:
            month, year = 12, year - 1
    out = []
    for _ in range(count):
        out.append((year, month))
        month -= 1
        if month == 0:
            month, year = 12, year - 1
    out.reverse()                                   # cronológico
    # verificação dura: o fim do mês mais recente precisa ser anterior à emissão
    y, m = out[-1]
    end = dt.date(y, m, calendar.monthrange(y, m)[1])
    assert end < d, f"vazamento ORAS5: mês {y}-{m:02d} termina em {end} >= emissão {d}"
    return out


# --------------------------------------------------------------------------- dataset
class WeatherWindowDataset(Dataset):
    """Uma amostra = uma data de emissão. Devolve tensores prontos para o modelo."""

    def __init__(self, cfg, years: list[int], normalizer: Normalizer,
                 masks: EvaluationMasks, embargo_days: int = 0,
                 return_numpy: bool = False, inference: bool = False):
        from config import (ATMO_CHANNELS, OCEAN_CHANNELS, SURFACE_VARS, LEVEL_VARS,
                            PRESSURE_LEVELS, EXCEEDANCE_THRESHOLDS_MM, DRIZZLE_FLOOR_MM)
        self.cfg = cfg
        self.norm = normalizer
        self.masks = masks
        self.return_numpy = return_numpy
        self.atmo_channels = ATMO_CHANNELS
        self.ocean_channels = OCEAN_CHANNELS
        self.surface_vars = SURFACE_VARS
        self.level_vars = LEVEL_VARS
        self.n_levels = len(PRESSURE_LEVELS)
        self.thresholds = EXCEEDANCE_THRESHOLDS_MM
        self.drizzle = DRIZZLE_FLOOR_MM

        self.era = StorePool(cfg.paths.data_root, "ERA5", max_open=3,
                             cache_bytes=cfg.data.cache_bytes, allow_partial_year=inference)
        self.ora = StorePool(cfg.paths.data_root, "ORAS5", max_open=4,
                             cache_bytes=60_000_000, allow_partial_year=inference)
        available = self.era.available_years()
        first_year = min(available) if inference and available else cfg.data.first_year
        last_year = max(available) if inference and available else cfg.data.last_year
        self.axis = DayAxis(self.era, first_year, last_year)
        self.catalog = build_catalog(self.axis, years, cfg, embargo_days)

        self.ca, self.cb, self.cc, self.cd = cfg.domain.context_index()
        self.ta, self.tb, self.tc, self.td = cfg.domain.target_index()
        self.ctx_y = slice(self.ca, self.cb + 1)
        self.ctx_x = slice(self.cc, self.cd + 1)
        self.tgt_y = slice(self.ta, self.tb + 1)
        self.tgt_x = slice(self.tc, self.td + 1)

        n_slow = cfg.data.slow_days - (cfg.data.history_days if cfg.data.slow_disjoint else 0)
        if n_slow <= 0 or n_slow % cfg.data.slow_block_days:
            raise ValueError(
                "janela lenta inválida: (slow_days - history_days quando disjunta) "
                "deve ser positiva e divisível por slow_block_days")
        self.n_slow_blocks = n_slow // cfg.data.slow_block_days
        self.static_channel_names = static_channel_names(cfg)
        self.static = self._build_static()

    def __len__(self) -> int:
        return len(self.catalog)

    # ---------------------------------------------------------------- estáticos
    def _build_static(self) -> np.ndarray:
        """Invariantes dinâmicos: seis canais-base e orografia opcional."""
        from config import LAT0, LON0, DLAT, DLON
        h = self.cb - self.ca + 1
        w = self.cd - self.cc + 1
        lat = LAT0 + (np.arange(h) + self.ca) * DLAT
        lon = LON0 + (np.arange(w) + self.cc) * DLON
        lat2d = np.repeat(lat[:, None], w, 1).astype(np.float32)
        lon2d = np.repeat(lon[None, :], h, 0).astype(np.float32)
        ocean = self.masks.ocean_input.astype(np.float32)
        land = self.masks.context_land_fraction.astype(np.float32)
        # distância aproximada à costa, em células, por dilatação binária
        dist = np.full_like(land, 40.0, dtype=np.float32)
        frontier = (land > 0.5)
        cur = frontier.copy()
        for step in range(1, 41):
            grown = cur.copy()
            grown[1:] |= cur[:-1]; grown[:-1] |= cur[1:]
            grown[:, 1:] |= cur[:, :-1]; grown[:, :-1] |= cur[:, 1:]
            new = grown & ~cur
            dist[new] = step
            cur = grown
            if cur.all():
                break
        dist[frontier] = 0.0
        from config import configured_orography_file
        orography_file = configured_orography_file(self.cfg.paths)
        channels = [
            lat2d / 30.0, lon2d / 100.0, np.cos(np.deg2rad(lat2d)),
            land, ocean, np.tanh(dist / 10.0),
        ]
        if orography_file.exists():
            full = np.load(orography_file).astype(np.float32)
            if full.shape != (241, 481):
                raise ValueError(f"orografia deve ter shape (241,481), recebeu {full.shape}")
            if not np.isfinite(full).all():
                raise ValueError("orografia contém valores não finitos")
            oro = full[self.ca:self.cb + 1, self.cc:self.cd + 1]
            finite = oro[np.isfinite(oro)]
            center = float(np.median(finite)) if finite.size else 0.0
            q1, q3 = np.percentile(finite, [25, 75]) if finite.size else (0.0, 1.0)
            scale = max(float(q3 - q1) / 1.349, 1.0)
            oro = np.nan_to_num((oro - center) / scale).astype(np.float32)
            channels.append(oro)
        if tuple(self.static_channel_names) != static_channel_names(self.cfg):
            raise RuntimeError("contrato de canais estáticos mudou durante a montagem")
        return np.stack(channels).astype(np.float32)

    # ---------------------------------------------------------------- leitura
    def _read_atmo_block(self, g0: int, g1: int) -> np.ndarray:
        """[T, C, H, W] no recorte de contexto, sem normalizar."""
        t = g1 - g0
        h = self.cb - self.ca + 1
        w = self.cd - self.cc + 1
        out = np.empty((t, len(self.atmo_channels), h, w), np.float32)
        for k, name in enumerate(self.surface_vars):
            out[:, k] = self.axis.read_range(name, g0, g1, self.ctx_y, self.ctx_x)
            if name != "sst" and not np.isfinite(out[:, k]).all():
                raise ValueError(f"entrada atmosférica {name} contém lacunas em {self.axis.date(g0)}; revise chunks/dados")
        k = len(self.surface_vars)
        for name in self.level_vars:
            block = self.axis.read_range(name, g0, g1, self.ctx_y, self.ctx_x,
                                         level=slice(0, self.n_levels))
            if not np.isfinite(block).all():
                raise ValueError(f"entrada em níveis {name} contém lacunas em {self.axis.date(g0)}")
            for p in range(self.n_levels):
                out[:, k] = block[:, p]
                k += 1
        return out

    def _read_ocean(self, issue: np.datetime64) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        months = previous_complete_months(issue, self.cfg.data.ocean_months,
                                          self.cfg.data.ocean_extra_lag_months)
        h = self.cb - self.ca + 1
        w = self.cd - self.cc + 1
        out = np.empty((len(months), len(self.ocean_channels), h, w), np.float32)
        ages = np.empty(len(months), np.float32)
        month_idx = np.empty(len(months), np.int32)
        issue_d = issue.astype("datetime64[D]").astype(dt.date)
        for t, (year, month) in enumerate(months):
            store = self.ora(year)
            want = np.datetime64(f"{year:04d}-{month:02d}", "M")
            axis_months = store.dates.astype("datetime64[M]")
            hit = np.nonzero(axis_months == want)[0]
            if hit.size != 1:
                raise RuntimeError(f"mês ORAS5 {want} ausente ou duplicado em {store.name}")
            ti = int(hit[0])
            for c, name in enumerate(self.ocean_channels):
                out[t, c] = store.read(name, (slice(ti, ti + 1), self.ctx_y, self.ctx_x))[0]
            end = dt.date(year, month, calendar.monthrange(year, month)[1])
            ages[t] = (issue_d - end).days
            month_idx[t] = month
        return out, ages, month_idx

    def _normalize_atmo_days(self, raw: np.ndarray, g0: int) -> np.ndarray:
        """Transforma cada dia com a climatologia do seu próprio mês."""
        transformed = Normalizer.pre_transform_atmo(raw, self.atmo_channels)
        return np.stack([
            self.norm.apply_atmo(transformed[t], int(str(self.axis.date(g0 + t))[5:7]))
            for t in range(transformed.shape[0])
        ])

    # ---------------------------------------------------------------- item
    def _input_item(self, g0: int) -> dict:
        """Monta somente entradas causais; não toca nos rótulos futuros."""
        cfg = self.cfg
        issue = self.axis.date(g0)
        month = int(str(issue)[5:7])

        # ---- ramo rápido: t0-history .. t0-1
        fast_start = g0 - cfg.data.history_days
        fast_raw = self._read_atmo_block(fast_start, g0)
        fast = self._normalize_atmo_days(fast_raw, fast_start)

        # ---- ramo lento: blocos causais de 4 dias, disjunto do rápido
        slow_end = g0 - (cfg.data.history_days if cfg.data.slow_disjoint else 0)
        slow_start = slow_end - self.n_slow_blocks * cfg.data.slow_block_days
        slow_raw = self._read_atmo_block(slow_start, slow_end)
        slow_daily = self._normalize_atmo_days(slow_raw, slow_start)
        slow = slow_daily.reshape(self.n_slow_blocks, cfg.data.slow_block_days,
                                  *slow_daily.shape[1:]).mean(axis=1)

        # ---- oceano: meses encerrados, anomalia via normalização mensal
        if cfg.model.use_ocean:
            ocean_raw, ages, omonths = self._read_ocean(issue)
            ocean_valid = np.isfinite(ocean_raw).all(axis=1, keepdims=True)
            ocean_valid &= self.masks.ocean_input[None, None].astype(bool)
            ocean = self.norm.apply_ocean(ocean_raw, omonths)
        else:
            h = self.cb - self.ca + 1
            w = self.cd - self.cc + 1
            ocean = np.zeros((cfg.data.ocean_months, len(self.ocean_channels), h, w), np.float32)
            ages = np.zeros(cfg.data.ocean_months, np.float32)
            ocean_valid = np.zeros((cfg.data.ocean_months, 1, h, w), bool)

        persistence = self.axis.read_range("tp", g0 - 1, g0, self.tgt_y, self.tgt_x)[0] * 1000
        persistence_valid = np.isfinite(persistence) & (persistence >= 0)
        persistence = np.where(persistence_valid, persistence, 0).astype(np.float32)
        train_weights = np.broadcast_to(self.masks.area_weight, self.masks.land_fraction.shape).copy()
        train_weights = (train_weights / train_weights.sum()).astype(np.float32)

        return {
            "x_fast": fast,                                   # [T, C, H, W]
            "x_slow": slow,                                   # [S, C, H, W]
            "x_ocean": ocean,                                 # [12, 5, H, W]
            "x_static": self.static,                          # [C_static, H, W]
            "ocean_age_days": ages,                           # [12]
            "calendar": self._calendar_features(issue),       # [4]
            "land_fraction": self.masks.land_fraction,
            "regional_weights": self.masks.regional_weights,
            "regional_train_weights": train_weights,          # terra+mar, apenas loss
            "rmr_weights": self.masks.rmr_weights,
            "ocean_input_mask": self.masks.ocean_input.astype(np.float32)[None],
            "ocean_time_valid": ocean_valid.astype(np.float32),  # [M,1,H,W]
            "persistence_mm": persistence,
            "persistence_valid": persistence_valid.astype(np.float32),
            "issue_date": str(issue)[:10],
            "month": month,
        }

    def _to_tensors(self, item: dict) -> dict:
        if _HAS_TORCH and not self.return_numpy:
            for key, value in list(item.items()):
                if isinstance(value, np.ndarray):
                    item[key] = torch.from_numpy(np.ascontiguousarray(value))
        return item

    def inputs_for_issue(self, issue: str | np.datetime64) -> dict:
        """Entrada operacional para uma emissão, sem exigir observação D0..D+8."""
        issue = np.datetime64(issue, "D")
        g0 = self.axis.index(issue)
        if self.axis.date(g0) != issue:
            raise KeyError(f"data {issue} não pertence ao eixo ERA5")
        need_back = (self.cfg.data.history_days
                     + self.n_slow_blocks * self.cfg.data.slow_block_days
                     if self.cfg.data.slow_disjoint
                     else max(self.cfg.data.history_days, self.cfg.data.slow_days))
        if g0 < need_back or g0 > self.axis.total:
            raise IndexError(f"histórico insuficiente para emissão {issue}")
        return self._to_tensors(self._input_item(g0))

    def __getitem__(self, i: int) -> dict:
        cfg = self.cfg
        g0 = self.catalog.issues[i]
        item = self._input_item(g0)

        # ---- alvo: D0 .. D+8 em mm/dia
        leads = cfg.data.lead_days
        tgt = self.axis.read_range("tp", g0 + leads[0], g0 + leads[-1] + 1,
                                   self.tgt_y, self.tgt_x) * 1000.0
        tgt = tgt[[l - leads[0] for l in leads]].astype(np.float32)
        valid = np.isfinite(tgt) & (tgt >= 0)
        # Rótulos inválidos nunca viram observações secas: validade acompanha os zeros.
        tgt = np.where(valid, tgt, 0).astype(np.float32)
        from config import RAIN_CLASS_BOUNDARIES_MM
        labels = np.digitize(tgt, RAIN_CLASS_BOUNDARIES_MM, right=False).astype(np.int64)
        labels[~valid] = -1

        item.update({
            "y_rain_mm": tgt,                                 # [9, Ht, Wt]
            "target_valid": valid.astype(np.float32),
            "y_class": labels,                               # seis classes; -1 inválido
        })
        return self._to_tensors(item)

    @staticmethod
    def _calendar_features(issue: np.datetime64) -> np.ndarray:
        d = issue.astype("datetime64[D]").astype(dt.date)
        doy = d.timetuple().tm_yday
        n = 366 if calendar.isleap(d.year) else 365
        a = 2 * np.pi * doy / n
        b = 2 * np.pi * (d.month - 1) / 12
        return np.array([np.sin(a), np.cos(a), np.sin(b), np.cos(b)], np.float32)


# --------------------------------------------------------------------------- sampler
class ChunkBlockSampler(Sampler):
    """Batches dentro do mesmo bloco de 46 dias — o chunk temporal dos stores.

    Sem isto, cada dia aleatório toca 16 chunks por variável, cada um carregando
    46 dias: a leitura é amplificada ~46x. Com isto, o custo é amortizado no bloco.
    """

    def __init__(self, dataset: WeatherWindowDataset, batch_size: int,
                 shuffle: bool = True, drop_last: bool = False, seed: int = 0,
                 rank: int = 0, world_size: int = 1):
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        if not 0 <= rank < world_size:
            raise ValueError(f"rank/world_size inválidos: {rank}/{world_size}")
        self.epoch = 0
        chunk = dataset.cfg.data.chunk_days
        blocks: dict[int, list[int]] = {}
        for idx, g in enumerate(dataset.catalog.issues):
            year_local = dataset.axis.locate(g) if hasattr(dataset, "axis") else (0, g)
            key = (year_local[0], year_local[1] // chunk)
            blocks.setdefault(key, []).append(idx)
        self.blocks = [v for _, v in sorted(blocks.items())]

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        order = rng.permutation(len(self.blocks)) if self.shuffle else range(len(self.blocks))
        batches: list[list[int]] = []
        for b in order:
            ids = list(self.blocks[b])
            if self.shuffle:
                rng.shuffle(ids)
            for k in range(0, len(ids), self.batch_size):
                batch = ids[k:k + self.batch_size]
                if self.drop_last and len(batch) < self.batch_size:
                    continue
                batches.append(batch)
        # Cada rank recebe batches inteiros. O corte garante igual número de
        # passos em DDP, evitando deadlock no all-reduce da retropropagação.
        usable = (len(batches) // self.world_size) * self.world_size
        for batch in batches[:usable][self.rank::self.world_size]:
            yield batch

    def __len__(self) -> int:
        total = 0
        for block in self.blocks:
            total += (len(block) // self.batch_size if self.drop_last
                      else -(-len(block) // self.batch_size))
        return total // self.world_size


def collate(batch: list[dict]) -> dict:
    """Empilha tensores e mantém metadados como listas."""
    out: dict = {}
    for key in batch[0]:
        values = [b[key] for b in batch]
        if _HAS_TORCH and torch.is_tensor(values[0]):
            out[key] = torch.stack(values)
        elif isinstance(values[0], np.ndarray):
            out[key] = np.stack(values)
        else:
            out[key] = values
    return out


def build_dataloader(cfg, years: list[int], normalizer: Normalizer,
                     masks: EvaluationMasks, train: bool = True,
                     embargo_days: int = 0, rank: int = 0,
                     world_size: int = 1, batch_size: int | None = None):
    """Fábrica única de DataLoader — usa o sampler de blocos em qualquer modo."""
    if not _HAS_TORCH:
        raise RuntimeError("torch é necessário para build_dataloader")
    from torch.utils.data import DataLoader
    dataset = WeatherWindowDataset(cfg, years, normalizer, masks, embargo_days)
    sampler = ChunkBlockSampler(dataset, batch_size or cfg.train.batch_size,
                                shuffle=train, drop_last=train, seed=cfg.train.seed,
                                rank=rank, world_size=world_size)
    loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=collate,
                        num_workers=cfg.train.num_workers,
                        pin_memory=cfg.resolved_device() == "cuda",
                        persistent_workers=cfg.train.num_workers > 0)
    return loader, dataset, sampler
