"""Helpers shared by the full-grid inference and the donor-day permutation (experiment 06, frozen weights).

Copied without changes of logic from the research scripts that produced the paper; only the cluster paths were
replaced by environment variables:
  CF_NETWORK   folder of ../network (code, artifacts, runs/checkpoints/experimento06/best_val_crps.pt)
  CF_DATA      folder of the ERA5/ORAS5 Zarr stores (see docs/data.md)
  CF_FULLGRID  output folder of full_grid_inference (condition A on the full 41 x 25 grid, 2015-2025)
  CF_ARCHIVED  optional: earlier archived blind-test run used as an extra numerical control (not distributed)
Functions
  prepare      load the experiment-06 checkpoint with its EMA weights, verified masks and normalization; dataset factory
  tensor/KEYS  move one dataset item to the GPU, batch of 1
  prob         one forward pass -> exceedance probabilities [9 leads, 9 thresholds, H, W] and mean rain (mm)
  controle_A   compare a recomputed condition A with the stored full-grid forecast (numerical control)
"""
import gc, json, os, sys
from dataclasses import replace
from pathlib import Path
import numpy as np

APP = Path(os.environ.get("CF_NETWORK", Path(__file__).resolve().parents[1] / "network"))
DADOS = Path(os.environ.get("CF_DATA", "/path/to/data_zarr"))
SIMETRIA = Path(os.environ.get("CF_FULLGRID", "full_grid"))
ARQUIVADA = Path(os.environ.get("CF_ARCHIVED", "archived_blind_test_run"))
LIMIARES = (1, 5, 10, 20, 30, 40, 50, 75, 100)
KEYS = ("x_fast", "x_slow", "x_static", "calendar", "x_ocean", "ocean_time_valid", "ocean_input_mask", "ocean_age_days")


def tensor(a):
    import torch
    return torch.from_numpy(np.ascontiguousarray(a)).unsqueeze(0).cuda()


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def prepare(project, data):
    sys.path.insert(0, str(project))
    import torch
    from config import (ATMO_CHANNELS, OCEAN_CHANNELS, RAIN_DISTRIBUTION_CONTRACT,
                        get_config, restore_checkpoint_config)
    from oceanatmo.checkpoint import read_verified_checkpoint
    from oceanatmo.data_loader import WeatherWindowDataset
    from oceanatmo.masks import EvaluationMasks, cos_latitude, verify_frozen_masks
    from oceanatmo.model import build_model
    from oceanatmo.normalization import load_matching_normalizer
    from oceanatmo.runtime import validate_static_channels

    if not torch.cuda.is_available():
        raise RuntimeError("Esta execucao requer GPU alocada; CUDA indisponivel.")
    torch.set_num_threads(2)
    cfg = get_config("cluster", str(data))
    ckpt = cfg.paths.checkpoints / "experimento06/best_val_crps.pt"
    state = read_verified_checkpoint(ckpt)
    saved = state["config"]
    cfg = restore_checkpoint_config(cfg, saved)
    if cfg.train.amp_dtype == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("GPU sem BF16 para reproduzir o checkpoint.")
    cfg = cfg.with_(data=replace(cfg.data, cache_bytes=32*1024**2))
    fold = int(saved["fold"])
    tr0, tr1, va0, va1 = cfg.split.folds[fold]
    if (fold, cfg.data.history_days, cfg.model.use_ocean) != (8, 16, True):
        raise ValueError("Esperado experimento 06, dobra 8, 16 dias e ORAS5.")
    maskfile = cfg.paths.artifacts_root / "masks/evaluation.npz"
    with np.load(maskfile, allow_pickle=False) as z:
        fields = {k: z[k] for k in ("land_fraction", "regional", "rmr_weights",
                                    "ocean_input", "context_land_fraction")}
        ta, tb, _, _ = cfg.domain.target_index()
        masks = EvaluationMasks(**fields, ids=json.loads(str(z["manifest"]))["ids"],
                                area_weight=cos_latitude(ta, tb-ta+1)[:, None])
    verify_frozen_masks(cfg, masks)
    ids = state["data_ids"]
    stats = cfg.paths.artifacts_root / "stats" / f"norm_stats_fold{fold}.npz"
    _, norm = load_matching_normalizer(stats, ids["STATS_ID"])
    norm.validate_contract(cfg, list(range(tr0, tr1+1)), allow_provisional=False)
    if ids != {**masks.ids, "STATS_ID": norm.stats_id,
               "LABEL_CONTRACT_ID": RAIN_DISTRIBUTION_CONTRACT}:
        raise ValueError("Invariantes ou normalizacao divergentes.")
    def dataset(lo, hi):
        return WeatherWindowDataset(cfg, list(range(lo, hi+1)), norm, masks,
                                    cfg.split.embargo_days, return_numpy=True)
    validation = dataset(va0, va1)
    validate_static_channels(saved, validation.static_channel_names, len(validation.static))
    model = build_model(cfg, len(ATMO_CHANNELS), len(OCEAN_CHANNELS),
                        len(validation.static), cfg.domain.target_slice_within_context())
    weights = state["model_state_dict"]
    ema = state["ema_state_dict"]
    if set(ema) != {k for k, v in weights.items() if v.is_floating_point()}:
        raise ValueError("Checkpoint EMA incompleto.")
    weights.update(ema)
    model.load_state_dict(weights, strict=True)
    del weights, ema, state
    gc.collect()
    return cfg, validation, dataset, model.eval().requires_grad_(False).cuda(), ckpt


def gravar_json(path, valor):
    tmp = path.with_suffix(".tmp"); tmp.write_text(json.dumps(valor, indent=1, ensure_ascii=False)); tmp.replace(path)


def doy366(datas):
    """Dia do ano 0..365 em calendário bissexto: 29/02 = 59 e 01/03 = 60 em qualquer ano."""
    d = np.asarray(datas, "datetime64[D]"); y = d.astype("datetime64[Y]")
    i = (d - y).astype(int); ano = y.astype(int) + 1970
    bissexto = (ano % 4 == 0) & ((ano % 100 != 0) | (ano % 400 == 0))
    return np.where(~bissexto & (i >= 59), i + 1, i)


def controle_A(data, P0, rmr_weights):
    """Controle numérico: condição A contra a inferência em grade completa ou, na falta, contra a rodada arquivada (RMR)."""
    for sub in ("teste", "historico"):
        f = SIMETRIA / sub / "datas" / (data + ".npz")
        if f.exists():
            with np.load(f, allow_pickle=False) as z:
                return float(abs(P0 - z["p"][0]).max()), "grade_completa"
    f = ARQUIVADA / (data + ".npz")
    if f.exists():
        with np.load(f, allow_pickle=False) as z:
            r, c = np.nonzero(rmr_weights > 0)
            sel = [LIMIARES.index(x) for x in (1, 10, 20, 50, 100)]
            return float(abs(P0[:, sel][:, :, r, c] - z["exceedance"][0]).max()), "rodada_arquivada"
    return np.nan, "sem_referencia"


def prob(model, cfg, batch):
    """Igual à da inferência em grade completa: uma passada, lote 1 -> (p [9 horizontes, 9 limiares, H, W], média [9, H, W])."""
    import torch
    from oceanatmo.runtime import amp_context
    from oceanatmo.losses import RainDistribution
    with amp_context(cfg, "cuda"), torch.inference_mode():
        logits = model(batch)
    dist = RainDistribution(logits.float(), cfg.model.mixture_components, cfg.model.mixture_family)
    p = torch.stack([dist.exceedance(t)[0, :, 0] for t in LIMIARES], dim=1)
    m = dist.mean_mm()[0, :, 0]
    out, media = p.cpu().numpy(), m.float().cpu().numpy()
    if not (np.isfinite(out).all() and np.isfinite(media).all()):
        raise ValueError("saída não finita")
    return out, media
