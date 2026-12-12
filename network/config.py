"""Configuração única do projeto.

Regra de ouro deste arquivo: **nenhum caminho, IP ou credencial aparece em
qualquer outro módulo**. Tudo é resolvido aqui, a partir de `ENV_MODE`.

Resolução, em ordem de precedência:

1. argumento de linha de comando (``--env-mode``, ``--data-root``, ...);
2. variáveis de ambiente (``ENV_MODE``, ``OAF_DATA_ROOT``, ``OAF_RUNS_ROOT``);
3. arquivo ``.env`` na raiz do projeto;
4. padrão do perfil (``local`` ou ``cluster``);
5. falha explícita — nunca há fallback silencioso para outro dataset.

Uso típico::

    from config import get_config
    cfg = get_config()                 # lê ENV_MODE do ambiente/.env
    cfg = get_config(env_mode="cluster")

No cluster, o processo abre caminhos POSIX locais (``/path/to/data_zarr``).
O endereço ``sftp://...`` é meio de transferência, não caminho de execução:
nenhum módulo deste projeto abre arquivos por SFTP.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

EnvMode = Literal["local", "cluster"]

PROJECT_ROOT = Path(__file__).resolve().parent

# --------------------------------------------------------------------------- .env
def _load_dotenv(path: Path) -> dict[str, str]:
    """Parser mínimo de .env — sem dependência externa, sem interpolação."""
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


_DOTENV = _load_dotenv(PROJECT_ROOT / ".env")


def _env(key: str, default: str | None = None) -> str | None:
    return os.environ.get(key) or _DOTENV.get(key) or default


# --------------------------------------------------------------------------- perfis
PROFILES: dict[str, dict[str, str]] = {
    "local": {
        "data_root": r"/path/to/data_zarr",
        # Mantém saídas dentro do projeto, facilitando espelhamento e backup.
        "runs_root": str(PROJECT_ROOT / "runs"),
        "device": "auto",
    },
    "cluster": {
        # Caminhos POSIX vistos pelo processo no nó; SFTP é apenas transporte.
        "data_root": "/path/to/data_zarr",
        "runs_root": str(PROJECT_ROOT / "runs"),
        "device": "auto",
    },
}

# --------------------------------------------------------------------------- grade
LAT0, LON0 = 30.0, -100.0
DLAT, DLON = -0.25, 0.25
NLAT, NLON = 241, 481


def lat_index(v: float) -> int:
    return int(round((v - LAT0) / DLAT))


def lon_index(v: float) -> int:
    return int(round((v - LON0) / DLON))


# --------------------------------------------------------------------------- canais
SURFACE_VARS = ["cape", "msl", "slhf", "sshf", "sst", "t2m", "tcwv", "tp", "u10", "v10"]
LEVEL_VARS = ["q", "u", "v", "w", "z"]
PRESSURE_LEVELS = [850, 500, 200]          # ordem física dos stores
ATMO_CHANNELS = SURFACE_VARS + [f"{v}{p}" for v in LEVEL_VARS for p in PRESSURE_LEVELS]
OCEAN_CHANNELS = ["sohtc300", "somxl010", "sosaline", "sossheig", "sosstsst"]

TARGET_VAR = "tp"                          # metros no store -> mm/dia no rótulo
ROBUST_SCALE_VARS = {"slhf", "sshf"}       # cauda pesada: mediana/IQR
MASKED_ATMO_VARS = {"sst"}                 # NaN físico -> 0 depois de padronizar
DRIZZLE_FLOOR_MM = 1                       # chuva <1 vira zero SOMENTE no alvo censurado
RAIN_CLASS_BOUNDARIES_MM = (1, 10, 20, 50, 100)
RAIN_CLASS_NAMES = ("<1", "1-<10", "10-<20", "20-<50", "50-<100", ">=100")
EXCEEDANCE_THRESHOLDS_MM = RAIN_CLASS_BOUNDARIES_MM
LEGACY_EXCEEDANCE_THRESHOLDS_MM = (25,)     # comparação histórica; não é borda de classe
RAIN_DISTRIBUTION_CONTRACT = "shifted_hurdle_v2"


# --------------------------------------------------------------------------- dataclasses
@dataclass(frozen=True)
class Paths:
    data_root: Path
    runs_root: Path
    artifacts_root: Path
    project_root: Path = PROJECT_ROOT

    @property
    def checkpoints(self) -> Path:
        return self.runs_root / "checkpoints"

    @property
    def logs(self) -> Path:
        return self.runs_root / "logs"

    @property
    def forecasts(self) -> Path:
        return self.runs_root / "forecasts"

    @property
    def stats_file(self) -> Path:
        return self.artifacts_root / "stats" / "norm_stats.npz"

    @property
    def default_lsm_file(self) -> Path:
        return self.artifacts_root / "masks" / "era5_lsm.npy"

    @property
    def default_orography_file(self) -> Path:
        return self.artifacts_root / "masks" / "era5_orography.npy"

    def ensure(self) -> None:
        for p in (self.runs_root, self.checkpoints, self.logs, self.forecasts,
                  self.artifacts_root / "stats"):
            p.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class DomainConfig:
    """Recortes espaciais. O alvo tem de estar contido no contexto."""
    context_bbox: tuple[float, float, float, float] = (30.0, -30.0, -100.0, 20.0)
    target_bbox: tuple[float, float, float, float] = (-2.0, -12.0, -40.0, -34.0)
    # Envoltória declarada apenas para limitar o recorte/fallback; a avaliação
    # usa o polígono GeoJSON oficial quando ele está presente.
    rmr_bbox: tuple[float, float, float, float] = (-7.70, -8.45, -35.25, -34.75)

    def context_index(self) -> tuple[int, int, int, int]:
        n, s, w, e = self.context_bbox
        return lat_index(n), lat_index(s), lon_index(w), lon_index(e)

    def target_index(self) -> tuple[int, int, int, int]:
        n, s, w, e = self.target_bbox
        return lat_index(n), lat_index(s), lon_index(w), lon_index(e)

    def context_shape(self) -> tuple[int, int]:
        a, b, c, d = self.context_index()
        return b - a + 1, d - c + 1

    def target_shape(self) -> tuple[int, int]:
        a, b, c, d = self.target_index()
        return b - a + 1, d - c + 1

    def target_slice_within_context(self) -> tuple[slice, slice]:
        """Índices do alvo relativos ao recorte de contexto."""
        ca, _, cc, _ = self.context_index()
        ta, tb, tc, td = self.target_index()
        return slice(ta - ca, tb - ca + 1), slice(tc - cc, td - cc + 1)


@dataclass(frozen=True)
class DataConfig:
    """Janela temporal e regras causais."""
    history_days: int = 16                 # ramo rápido: t0-16 .. t0-1
    slow_days: int = 64                    # alcance total até D-64
    slow_block_days: int = 4               # com rápido=16: 48/4 = 12 blocos
    slow_disjoint: bool = True             # lento cobre D-64..D-17
    lead_days: tuple[int, ...] = tuple(range(0, 9))   # D0 .. D+8
    ocean_months: int = 12
    ocean_extra_lag_months: int = 0        # atraso adicional de disponibilidade
    first_year: int = 1960                 # início do conjunto multimodal
    last_year: int = 2025
    chunk_days: int = 46                   # igual ao chunk dos stores ERA5
    cache_bytes: int = 256_000_000          # por store e por processo; RAM, não VRAM


@dataclass(frozen=True)
class SplitConfig:
    """Protocolo temporal. As dobras encerram em 2019: 2020-21 calibra, 2022-25 é cego."""
    folds: tuple[tuple[int, int, int, int], ...] = (
        # (treino_ini, treino_fim, val_ini, val_fim)  -> avaliação = val_fim+1 .. val_fim+5
        (1960, 1974, 1975, 1979),
        (1960, 1979, 1980, 1984),
        (1960, 1984, 1985, 1989),
        (1960, 1989, 1990, 1994),
        (1960, 1994, 1995, 1999),
        (1960, 1999, 2000, 2004),
        (1960, 2004, 2005, 2009),
        (1960, 2009, 2010, 2014),
        (1960, 2014, 2015, 2019),
    )
    calibration_years: tuple[int, int] = (2020, 2021)
    blind_test_years: tuple[int, int] = (2022, 2025)
    embargo_days: int = 73                 # max(contexto 64, ...) + 9 dias de lead


@dataclass(frozen=True)
class ModelConfig:
    encoder_channels: tuple[int, ...] = (64, 128, 192, 256, 384)
    convlstm_scales: tuple[int, ...] = (2, 3, 4)     # índices das escalas com recorrência
    convlstm_hidden: tuple[int, ...] = (192, 256, 384)
    graph_blocks: int = 6
    ocean_latent_channels: int = 256
    ocean_channels_enc: tuple[int, ...] = (32, 64, 128, 256)
    mixture_components: int = 3
    mixture_family: Literal["gamma", "lognormal"] = "gamma"
    use_ocean: bool = True                 # flag de ablação B4 -> B5
    use_graph: bool = True                 # flag de ablação B5 -> B6
    use_recurrence: bool = True            # flag de ablação B3 -> B4
    dropout: float = 0.10
    stochastic_depth: float = 0.05
    norm_groups: int = 8


@dataclass(frozen=True)
class TrainConfig:
    learning_rate: float = 2e-4
    weight_decay: float = 1e-4
    betas: tuple[float, float] = (0.9, 0.95)
    warmup_fraction: float = 0.05
    min_lr: float = 2e-6
    grad_clip_norm: float = 1.0
    batch_size: int = 1
    accumulation_steps: int = 16           # batch efetivo 16, GPU única
    epochs: int = 100
    early_stopping_patience: int = 15
    ema_decay: float = 0.9999
    num_workers: int = 0                   # aumentar só após medir RAM/I/O
    seed: int = 1
    amp_dtype: Literal["bf16", "fp16", "off"] = "bf16"
    checkpoint_every_steps: int = 500
    keep_last_checkpoints: int = 3
    monitor_metric: str = "val_crps"       # menor é melhor
    monitor_mode: Literal["min", "max"] = "min"
    # pesos da loss (defaults de partida, não resultados)
    w_nll: float = 1.00
    w_exceedance: float = 0.10
    w_soft_fss: float = 0.10
    w_gradient: float = 0.05
    w_rps: float = 0.0                    # RPS é sempre métrica; auxiliar opcional
    lambda_land: float = 0.5
    lambda_rmr: float = 0.3


@dataclass(frozen=True)
class Config:
    env_mode: EnvMode
    paths: Paths
    domain: DomainConfig = field(default_factory=DomainConfig)
    data: DataConfig = field(default_factory=DataConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    device: str = "auto"

    def resolved_device(self) -> str:
        if self.device != "auto":
            return self.device
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def with_(self, **kw) -> "Config":
        """Cópia com campos substituídos — útil em testes e varreduras."""
        return replace(self, **kw).validate()

    def validate(self) -> "Config":
        for bbox in (self.domain.context_bbox, self.domain.target_bbox):
            n, s, w, e = bbox
            if not (-30 <= s < n <= 30 and -100 <= w < e <= 20):
                raise ValueError(f"bbox fora da grade ou invertida: {bbox}")
            for value, origin, step in ((n, LAT0, DLAT), (s, LAT0, DLAT),
                                         (w, LON0, DLON), (e, LON0, DLON)):
                index = (value - origin) / step
                if abs(index - round(index)) > 1e-8:
                    raise ValueError(f"borda {value} não coincide com centro da grade")
        n, s, w, e = self.domain.rmr_bbox
        if not (-30 <= s < n <= 30 and -100 <= w < e <= 20):
            raise ValueError(f"rmr_bbox fora da grade regional: {self.domain.rmr_bbox}")
        ys, xs = self.domain.target_slice_within_context()
        h, w = self.domain.context_shape()
        if not (0 <= ys.start < ys.stop <= h and 0 <= xs.start < xs.stop <= w):
            raise ValueError("alvo deve estar contido no contexto")
        d, t, m = self.data, self.train, self.model
        slow = d.slow_days - (d.history_days if d.slow_disjoint else 0)
        if (min(d.history_days, d.slow_block_days, d.ocean_months, d.cache_bytes) <= 0
                or slow <= 0 or slow % d.slow_block_days or d.ocean_extra_lag_months < 0):
            raise ValueError("janelas temporais/cache inválidos")
        if not d.lead_days or tuple(sorted(set(d.lead_days))) != tuple(d.lead_days) or min(d.lead_days) < 0:
            raise ValueError("leads devem ser únicos, crescentes e não negativos")
        if min(t.batch_size, t.accumulation_steps, t.epochs, t.early_stopping_patience,
               t.checkpoint_every_steps, t.keep_last_checkpoints) < 1 or t.num_workers < 0:
            raise ValueError("parâmetros de execução devem ser positivos")
        if t.monitor_metric not in {"val_crps", "val_loss"} or t.monitor_mode != "min":
            raise ValueError("seleção suportada: val_crps ou val_loss, sempre modo min")
        if len(m.encoder_channels) != 5 or m.convlstm_scales != (2, 3, 4):
            raise ValueError("esta versão usa cinco escalas e recorrência nas escalas 2,3,4")
        if len(m.convlstm_hidden) != 3 or m.convlstm_hidden[-1] != m.encoder_channels[-1]:
            raise ValueError("hidden do gargalo deve casar com o ramo lento")
        if m.convlstm_hidden[-1] % 8 or m.ocean_latent_channels % 4:
            raise ValueError("larguras devem ser divisíveis pelo número de cabeças de atenção")
        return self


# --------------------------------------------------------------------------- fábrica
def get_config(env_mode: str | None = None,
               data_root: str | os.PathLike | None = None,
               runs_root: str | os.PathLike | None = None,
               require_data: bool = True,
               **overrides) -> Config:
    """Constrói a configuração resolvendo caminhos pelo perfil de ambiente."""
    explicit_mode = env_mode is not None
    mode = (env_mode or _env("ENV_MODE") or "local").lower()
    if mode not in PROFILES:
        raise ValueError(f"ENV_MODE inválido: {mode!r}. Use {list(PROFILES)}.")

    profile = PROFILES[mode]
    # Um --env-mode explícito não pode herdar acidentalmente o OAF_DATA_ROOT
    # do .env de outro ambiente (por exemplo, abrir o projeto local com o
    # caminho POSIX do cluster). Variáveis reais do processo e argumentos
    # continuam tendo precedência.
    foreign_dotenv = explicit_mode and mode != _DOTENV.get("ENV_MODE", "local").lower()
    dotenv_data = None if foreign_dotenv else _DOTENV.get("OAF_DATA_ROOT")
    dotenv_runs = None if foreign_dotenv else _DOTENV.get("OAF_RUNS_ROOT")
    dotenv_artifacts = None if foreign_dotenv else _DOTENV.get("OAF_ARTIFACTS_ROOT")
    droot = Path(data_root or os.environ.get("OAF_DATA_ROOT") or dotenv_data or profile["data_root"])
    rroot = Path(runs_root or os.environ.get("OAF_RUNS_ROOT") or dotenv_runs or profile["runs_root"])
    aroot = Path(os.environ.get("OAF_ARTIFACTS_ROOT") or dotenv_artifacts or (PROJECT_ROOT / "artifacts"))

    if require_data and not droot.is_dir():
        raise FileNotFoundError(
            f"data_root não existe: {droot}\n"
            f"ENV_MODE={mode}. Defina OAF_DATA_ROOT ou corrija PROFILES em config.py.\n"
            f"Este projeto nunca cai silenciosamente para outro dataset."
        )

    paths = Paths(data_root=droot, runs_root=rroot, artifacts_root=aroot)
    return Config(env_mode=mode, paths=paths, device=profile["device"], **overrides).validate()


def restore_checkpoint_config(cfg: Config, saved: dict | None) -> Config:
    """Restaura arquitetura/janelas gravadas no checkpoint para inferência.

    Caminhos e ``ENV_MODE`` continuam vindo do ambiente atual; somente campos
    científicos reproduzíveis são restaurados. Assim o mesmo peso roda local e
    no cluster sem carregar caminhos antigos embutidos no arquivo.
    """
    if not saved:
        return cfg
    classes = {"domain": DomainConfig, "data": DataConfig, "split": SplitConfig,
               "model": ModelConfig, "train": TrainConfig}
    tuple_fields = {
        "domain": {"context_bbox", "target_bbox", "rmr_bbox"},
        "data": {"lead_days"},
        "split": {"folds", "calibration_years", "blind_test_years"},
        "model": {"encoder_channels", "convlstm_scales", "convlstm_hidden",
                  "ocean_channels_enc"},
        "train": {"betas"},
    }
    overrides = {}
    for section, cls in classes.items():
        if section not in saved:
            continue
        values = dict(saved[section])
        for name in tuple_fields[section]:
            if name in values:
                values[name] = tuple(values[name])
        if section == "split" and "folds" in values:
            values["folds"] = tuple(tuple(f) for f in values["folds"])
        overrides[section] = cls(**values)
    return cfg.with_(**overrides)


def _configured_path(value: str | None, default: Path) -> Path:
    if not value:
        return default
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def configured_lsm_file(paths: Paths) -> Path:
    """Resolve a LSM oficial sem permitir fallback silencioso para proxy."""
    override = _env("OAF_LSM_FILE")
    if override:
        return _configured_path(override, paths.default_lsm_file)
    if paths.default_lsm_file.exists():
        return paths.default_lsm_file
    return paths.artifacts_root / "invariants" / "lsm.npy"


def configured_orography_file(paths: Paths) -> Path:
    """Resolve a orografia opcional, incluindo a porta de entrada ERA5."""
    override = _env("OAF_OROGRAPHY_FILE")
    if override:
        return _configured_path(override, paths.default_orography_file)
    if paths.default_orography_file.exists():
        return paths.default_orography_file
    return paths.artifacts_root / "invariants" / "orography.npy"


if __name__ == "__main__":                                  # diagnóstico rápido
    cfg = get_config()
    print(f"ENV_MODE       : {cfg.env_mode}")
    print(f"data_root      : {cfg.paths.data_root}")
    print(f"runs_root      : {cfg.paths.runs_root}")
    print(f"contexto       : {cfg.domain.context_shape()}  idx {cfg.domain.context_index()}")
    print(f"alvo           : {cfg.domain.target_shape()}  idx {cfg.domain.target_index()}")
    print(f"canais atmosfera: {len(ATMO_CHANNELS)} | oceano: {len(OCEAN_CHANNELS)}")
    print(f"leads          : D+{cfg.data.lead_days[0]} .. D+{cfg.data.lead_days[-1]}")
    print(f"device         : {cfg.resolved_device()}")
