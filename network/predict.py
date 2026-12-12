#!/usr/bin/env python3
"""Inferência probabilística D0..D+8 para uma emissão disponível no ERA5.

O script monta apenas as entradas causais; não lê ``tp`` futuro. Com o acervo
atual (até 2025), ele produz hindcasts operacionais. Para datas posteriores, os
stores ERA5/ORAS5 de entrada precisam ter sido atualizados previamente.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (ATMO_CHANNELS, DLAT, DLON, EXCEEDANCE_THRESHOLDS_MM,
                    LAT0, LON0, OCEAN_CHANNELS, get_config,
                    restore_checkpoint_config, RAIN_CLASS_NAMES, RAIN_DISTRIBUTION_CONTRACT)
from oceanatmo.checkpoint import CheckpointManager, ExponentialMovingAverage, read_verified_checkpoint
from oceanatmo.data_loader import WeatherWindowDataset
from oceanatmo.losses import RainDistribution
from oceanatmo.masks import build_evaluation_masks
from oceanatmo.model import build_model
from oceanatmo.normalization import load_matching_normalizer
from oceanatmo.runtime import amp_context, validate_static_channels

def main() -> int:
    ap = argparse.ArgumentParser(description="Previsão probabilística de chuva D0..D+8")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--date", required=True, help="data de emissão AAAA-MM-DD")
    ap.add_argument("--env-mode", choices=["local", "cluster"], default=None)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--runs-root", default=None)
    ap.add_argument("--stats", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--use-raw-weights", action="store_true")
    args = ap.parse_args()

    checkpoint_path = Path(args.checkpoint)
    header = read_verified_checkpoint(checkpoint_path)
    cfg = restore_checkpoint_config(
        get_config(args.env_mode, args.data_root, args.runs_root), header.get("config"))
    cfg.paths.ensure()
    device = cfg.resolved_device()
    masks = build_evaluation_masks(cfg)

    stats_path = Path(args.stats) if args.stats else cfg.paths.stats_file
    expected_stats_id = header.get("data_ids", {}).get("STATS_ID")
    stats_path, normalizer = load_matching_normalizer(stats_path, expected_stats_id)

    issue = np.datetime64(args.date, "D")
    dataset = WeatherWindowDataset(cfg, [int(str(issue)[:4])], normalizer, masks,
                                   embargo_days=0, inference=True)
    item = dataset.inputs_for_issue(issue)
    batch = {k: (v.unsqueeze(0).to(device) if torch.is_tensor(v) else [v])
             for k, v in item.items()}

    n_static = int(dataset.static.shape[0])
    validate_static_channels(header["config"], dataset.static_channel_names, n_static)
    model = build_model(cfg, len(ATMO_CHANNELS), len(OCEAN_CHANNELS),
                        n_static, cfg.domain.target_slice_within_context())
    model.to(device)
    ema = ExponentialMovingAverage(model, cfg.train.ema_decay)
    manager = CheckpointManager(checkpoint_path.parent,
                                data_ids={**masks.ids, "STATS_ID": normalizer.stats_id,
                                          "LABEL_CONTRACT_ID": RAIN_DISTRIBUTION_CONTRACT})
    manager.load(checkpoint_path, model=model, ema=ema)
    if not args.use_raw_weights:
        ema.copy_to(model)
    model.eval()

    with torch.inference_mode():
        with amp_context(cfg, device):
            raw = model(batch)
        distribution = RainDistribution(raw.float(), cfg.model.mixture_components,
                                        cfg.model.mixture_family)
        mean = distribution.mean_mm()[0, :, 0].cpu().numpy()
        probabilities = np.stack([
            distribution.exceedance(t)[0, :, 0].cpu().numpy()
            for t in EXCEEDANCE_THRESHOLDS_MM
        ], axis=1)  # [lead, threshold, lat, lon]
        class_probabilities = distribution.class_probabilities()[0].cpu().numpy()

    ta, tb, tc, td = cfg.domain.target_index()
    lat = LAT0 + np.arange(ta, tb + 1) * DLAT
    lon = LON0 + np.arange(tc, td + 1) * DLON
    destination = (Path(args.out) if args.out else
                   cfg.paths.forecasts / f"forecast_{str(issue)}.npz")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.with_suffix(".json").exists():
        raise FileExistsError(f"previsão já existe; use outro --out: {destination}")
    tmp = destination.with_name(destination.stem + ".tmp.npz")
    np.savez_compressed(
        tmp,
        expected_rain_mm=mean.astype(np.float32),
        exceedance_probability=probabilities.astype(np.float32),
        class_probability=class_probabilities.astype(np.float32),
        rain_class=class_probabilities.argmax(axis=1).astype(np.int8),
        thresholds_mm=np.asarray(EXCEEDANCE_THRESHOLDS_MM, np.float32),
        lead_days=np.asarray(cfg.data.lead_days, np.int16),
        latitude=lat.astype(np.float32), longitude=lon.astype(np.float32),
    )
    tmp.replace(destination)
    metadata = {
        "issue_date": str(issue),
        "atmosphere_last_input": str(issue - np.timedelta64(1, "D")),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "weights": "raw" if args.use_raw_weights else "ema",
        "STATS_ID": normalizer.stats_id,
        "label_contract_id": RAIN_DISTRIBUTION_CONTRACT,
        "class_labels_mm_24h": list(RAIN_CLASS_NAMES),
        "expected_rain_product": "mean_of_distribution_censored_below_1mm",
        "operational_status": "hindcast_or_experimental; input_publication_latency_not_certified",
        "temporal_resolution": "daily UTC-03; D0..D+8 ends at 216h",
        "data_ids": masks.ids,
        "shape": {"lead": len(cfg.data.lead_days),
                  "threshold": len(EXCEEDANCE_THRESHOLDS_MM),
                  "latitude": len(lat), "longitude": len(lon)},
    }
    destination.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
