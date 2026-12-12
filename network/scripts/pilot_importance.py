#!/usr/bin/env python3
"""Piloto de custo para importancia de variaveis: ate 16 datas de validacao.

Usa o checkpoint EMA e as metricas de evaluate.py, sem treinar, calibrar,
permutar variaveis ou abrir o teste. Gera apenas um pequeno JSON de tempos.
Uma amostra por vez, workers=0 e cache de 32 MiB por store/processo.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def pilot_indices(total: int, requested: int) -> list[int]:
    if not 2 <= requested <= 16:
        raise ValueError("O piloto aceita de 2 a 16 datas, incluindo o aquecimento.")
    if total < 2:
        raise ValueError("Validacao precisa ter pelo menos duas datas.")
    count = min(total, requested)
    return [i * (total - 1) // (count - 1) for i in range(count)]


def validation_years(cfg, fold: int) -> tuple[list[int], list[int]]:
    if not 0 <= fold < len(cfg.split.folds):
        raise ValueError("Dobra do checkpoint invalida.")
    tr_lo, tr_hi, va_lo, va_hi = cfg.split.folds[fold]
    if not tr_lo <= tr_hi < va_lo <= va_hi:
        raise ValueError("Periodos de treino/validacao invalidos ou sobrepostos.")
    years = list(range(va_lo, va_hi + 1))
    for lo, hi in (cfg.split.calibration_years, cfg.split.blind_test_years):
        if set(years).intersection(range(lo, hi + 1)):
            raise ValueError("O piloto recusa datas de calibracao ou teste cego.")
    return list(range(tr_lo, tr_hi + 1)), years


def require_same_ids(stored: dict, actual: dict) -> None:
    if stored != actual:
        raise RuntimeError("Artefatos/normalizacao nao correspondem ao checkpoint.")


def apply_ema(model, state: dict) -> None:
    """Copia EMA sem criar outra rede nem restaurar o otimizador."""
    import torch
    current = model.state_dict()
    expected = {k for k, v in current.items() if v.dtype.is_floating_point}
    if not state or set(state) != expected:
        raise RuntimeError("EMA ausente ou incompleta: nao usar pesos crus silenciosamente.")
    for key in expected:
        if state[key].shape != current[key].shape:
            raise RuntimeError(f"Forma EMA incompativel: {key}")
    with torch.no_grad():
        for key in expected:
            current[key].copy_(state[key])


def require_idle_gpu() -> None:
    """Conservador: nao inicia se houver outro processo CUDA visivel."""
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=15, check=True,
    )
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if any(not line.isdigit() for line in lines):
        raise RuntimeError("Nao foi possivel confirmar processos CUDA com nvidia-smi.")
    other = [pid for pid in lines if int(pid) != os.getpid()]
    if other:
        raise RuntimeError("GPU ja tem processos CUDA ativos (PID " + ", ".join(other) + ").")


def peak_ram_gib():
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / (1024**3 if sys.platform == "darwin" else 1024**2)
    except ImportError:
        return None


class TimedBatches:
    def __init__(self, loader, synchronize):
        self.loader = loader
        self.synchronize = synchronize
        self.records = []

    def __iter__(self):
        source = iter(self.loader)
        for i in range(len(self.loader)):
            started = time.perf_counter()
            batch = next(source)
            loaded = time.perf_counter()
            yield batch
            self.synchronize()
            elapsed = time.perf_counter() - started
            date = str(batch["issue_date"][0])
            self.records.append({"date": date, "total_seconds": elapsed,
                                 "read_seconds": loaded - started,
                                 "warmup": i == 0})
            print(f"[piloto] {i+1:02d}/{len(self.loader)} {date}: "
                  f"{elapsed:.2f}s (leitura {loaded-started:.2f}s)", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--samples", type=int, default=16, help="datas, entre 2 e 16")
    ap.add_argument("--precision", choices=("bf16", "off"), default="bf16")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    if not 2 <= args.samples <= 16:
        ap.error("--samples deve estar entre 2 e 16")
    if args.out and args.out.exists():
        raise FileExistsError(f"O piloto nao sobrescreve relatorios: {args.out}")
    started = time.perf_counter()
    require_idle_gpu()

    import torch
    from torch.utils.data import DataLoader, Subset
    from config import (ATMO_CHANNELS, OCEAN_CHANNELS, RAIN_DISTRIBUTION_CONTRACT,
                        get_config, restore_checkpoint_config)
    from evaluate import evaluate
    from oceanatmo.checkpoint import read_verified_checkpoint
    from oceanatmo.data_loader import WeatherWindowDataset, collate
    from oceanatmo.masks import build_evaluation_masks, verify_frozen_masks
    from oceanatmo.model import build_model
    from oceanatmo.normalization import load_matching_normalizer
    from oceanatmo.runtime import validate_static_channels

    if not torch.cuda.is_available():
        raise RuntimeError("Piloto requer CUDA; nao inicia inferencia longa em CPU.")
    if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 indisponivel nesta GPU.")
    torch.set_num_threads(2)
    torch.manual_seed(0)
    print("[piloto] verificando SHA-256 e carregando o checkpoint em CPU...", flush=True)
    payload = read_verified_checkpoint(args.checkpoint)
    saved = payload["config"]
    cfg = restore_checkpoint_config(get_config("cluster", args.data_root), saved)
    cfg = cfg.with_(device="cuda",
                    train=replace(cfg.train, batch_size=1, num_workers=0,
                                  amp_dtype=args.precision),
                    data=replace(cfg.data, cache_bytes=32 * 1024 * 1024))
    train_years, years = validation_years(cfg, int(saved["fold"]))
    out = args.out or cfg.paths.logs / (
        "importance_pilot_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + f"_{os.getpid()}.json")
    if out.exists():
        raise FileExistsError(f"Relatorio ja existe: {out}")
    if not (cfg.paths.artifacts_root / "masks" / "evaluation.npz").is_file():
        raise RuntimeError("Mascaras congeladas ausentes; piloto nao prepara artefatos.")
    masks = build_evaluation_masks(cfg)
    verify_frozen_masks(cfg, masks)
    _, normalizer = load_matching_normalizer(
        cfg.paths.stats_file, payload.get("data_ids", {}).get("STATS_ID"))
    normalizer.validate_contract(cfg, train_years, allow_provisional=False)
    ids = {**masks.ids, "STATS_ID": normalizer.stats_id,
           "LABEL_CONTRACT_ID": RAIN_DISTRIBUTION_CONTRACT}
    require_same_ids(payload.get("data_ids", {}), ids)
    dataset = WeatherWindowDataset(cfg, years, normalizer, masks,
                                   cfg.split.embargo_days)
    validate_static_channels(saved, dataset.static_channel_names, dataset.static.shape[0])
    indices = pilot_indices(len(dataset), args.samples)
    loader = DataLoader(Subset(dataset, indices), batch_size=1, num_workers=0,
                        collate_fn=collate, pin_memory=False)
    model = build_model(cfg, len(ATMO_CHANNELS), len(OCEAN_CHANNELS),
                        dataset.static.shape[0], cfg.domain.target_slice_within_context())
    model.load_state_dict(payload["model_state_dict"], strict=True)
    apply_ema(model, payload.get("ema_state_dict", {}))
    epoch = int(payload["epoch"])
    del payload
    gc.collect()
    model.eval().requires_grad_(False)
    model.to("cuda")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    setup_seconds = time.perf_counter() - started
    print(f"[piloto] EMA epoca {epoch}; {years[0]}-{years[-1]}; "
          f"{len(indices)} de {len(dataset)} datas; batch=1; workers=0", flush=True)
    timed = TimedBatches(loader, torch.cuda.synchronize)
    evaluation_start = time.perf_counter()
    with torch.inference_mode():
        measured = evaluate(model, timed, cfg, "cuda", climatology=None, n_samples=64,
                            cutoffs={"model": 0.5, "persistence": 0.5})
    evaluation_seconds = time.perf_counter() - evaluation_start
    if measured["catalog"]["issue_count"] != len(indices):
        raise RuntimeError("Numero de datas avaliadas difere do limite do piloto.")
    del measured  # Este piloto mede custo; nao publica scores de uma amostra pequena.
    steady = [row["total_seconds"] for row in timed.records[1:]]
    seconds_per_date = statistics.mean(steady)
    variables = len(ATMO_CHANNELS) + len(OCEAN_CHANNELS)
    passes = 1 + variables * 3
    estimates = {
        "variables": variables, "repeats_per_variable": 3, "passes": passes,
        "pilot_dates_hours": seconds_per_date * len(indices) * passes / 3600,
        "full_validation_hours": seconds_per_date * len(dataset) * passes / 3600,
        "limitations": "Projecao linear aproximada; sem leitura adicional de doadores, "
                       "perturbacoes, bootstrap final ou espera por recurso. "
                       "Cache/IO e custo das metricas podem mudar.",
    }
    report = {
        "kind": "importance_cost_pilot_only", "checkpoint": str(args.checkpoint.resolve()),
        "weights": "ema", "epoch": epoch, "years": years,
        "sample_indices": indices, "catalog_size": len(dataset),
        "issue_count": len(indices), "records": timed.records,
        "gpu": torch.cuda.get_device_name(), "precision": args.precision,
        "batch_size": 1, "num_workers": 0, "cache_bytes_per_store": cfg.data.cache_bytes,
        "crps_ensemble_samples": 64, "setup_seconds": setup_seconds,
        "evaluation_seconds": evaluation_seconds,
        "mean_seconds_per_date_excluding_warmup": seconds_per_date,
        "peak_gpu_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "peak_gpu_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
        "peak_process_ram_gib": peak_ram_gib(),
        "rough_estimates": estimates, "data_ids": ids,
        "note": "Sem treino, ranking, calibracao, teste cego ou ajuste de limiares. "
                "Inclui leitura, inferencia EMA, metricas regional/RMR e persistencia. "
                "Sem ajuste de climatologia. A amostra nao certifica habilidade em extremos.",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(f"\nPILOTO CONCLUIDO: {len(indices)} datas", flush=True)
    print(f"Preparacao: {setup_seconds:.1f}s | avaliacao: {evaluation_seconds:.1f}s")
    print(f"Media apos aquecimento: {seconds_per_date:.2f}s/data")
    print(f"Pico GPU alocado: {report['peak_gpu_allocated_gib']:.2f} GiB | "
          f"reservado: {report['peak_gpu_reserved_gib']:.2f} GiB")
    if report["peak_process_ram_gib"] is not None:
        print(f"Pico RAM do processo: {report['peak_process_ram_gib']:.2f} GiB")
    print(f"Estimativa {variables} variaveis x 3 repeticoes + original ({passes} passagens):")
    print(f"  mesmas {len(indices)} datas: {estimates['pilot_dates_hours']:.2f} horas")
    print(f"  {len(dataset)} datas: {estimates['full_validation_hours']:.2f} horas")
    print("Estimativas aproximadas; incluem metricas, excluem preparacao das perturbacoes.")
    print(f"Relatorio: {out}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nPiloto interrompido; nenhum peso foi alterado.", file=sys.stderr)
        raise SystemExit(130)
