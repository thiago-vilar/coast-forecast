#!/usr/bin/env python3
"""Treino em um processo do ``OceanAtmoForecastNet``.

Local::

    python train.py --env-mode local --fold 7

Cluster, uma GPU::

    ENV_MODE=cluster python train.py --fold 8 --batch-size 1 --grad-checkpoint

``last.pt``/``epoch_*.pt`` retomam somente épocas completas. Snapshots ``step_*``
guardam pesos e estado após optimizer/zero_grad para diagnóstico e inferência;
não retomam treino e nunca substituem last. Uma queda repete a época incompleta.
DDP está bloqueado nesta versão até validar CUDA, RNG por rank e retomada.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (ATMO_CHANNELS, EXCEEDANCE_THRESHOLDS_MM, OCEAN_CHANNELS,
                    RAIN_DISTRIBUTION_CONTRACT, get_config)
from oceanatmo.checkpoint import (CheckpointManager, ExponentialMovingAverage,
                                  PreemptionGuard, read_verified_checkpoint, unwrap_model)
from oceanatmo.data_loader import build_dataloader
from oceanatmo.runtime import amp_context, validate_static_channels
from oceanatmo.losses import ForecastLoss, RainDistribution
from oceanatmo.masks import build_evaluation_masks, verify_frozen_masks
from oceanatmo.metrics import MetricAccumulator
from oceanatmo.model import build_model
from oceanatmo.normalization import Normalizer, build_normalizer

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_distributed(cfg) -> tuple[int, int, int, str]:
    """Resolve um processo; bloqueia DDP não validado antes de qualquer treino."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        raise RuntimeError("DDP está bloqueado: retomada/RNG por rank ainda não validados. "
                           "Execute python train.py em uma GPU, sem torchrun multi-GPU.")
    if world_size != 1 or rank != 0 or local_rank != 0:
        raise RuntimeError("WORLD_SIZE/RANK/LOCAL_RANK incompatíveis com processo único")
    device = cfg.resolved_device()
    if device.startswith("cuda") and cfg.train.amp_dtype == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("Esta GPU não suporta BF16; use --precision fp16 ou off.")
    return rank, world_size, local_rank, device


def resolve_run_checkpoint(run_dir: Path, resume: str | None) -> Path | None:
    """Não sobrescreve uma experiência nem transforma um resume ausente em treino novo."""
    if resume:
        path = run_dir / "last.pt" if resume == "last" else Path(resume)
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint solicitado não existe: {path}. "
                                    "Uma primeira execução deve omitir --resume.")
        if path.resolve().parent != run_dir.resolve():
            raise ValueError("--resume deve pertencer ao --run-name selecionado; "
                             "não mescle estados de experiências diferentes.")
        return path
    if run_dir.exists() and any(p.name != ".gitkeep" for p in run_dir.iterdir()):
        raise FileExistsError(f"Experiência já existe: {run_dir}. "
                              "Use --resume last ou outro --run-name.")
    return None


def resolve_stats_path(cfg, fold: int, explicit: str | None) -> Path:
    if explicit is not None:
        path = Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(f"--stats não existe: {path}")
        return path
    return cfg.paths.stats_file.with_name(f"norm_stats_fold{fold}.npz")


def validate_resume_contract(saved: dict, current: dict) -> None:
    """Mudanças científicas ou no schedule exigem outra experiência.

    Caminhos, precisão, cache e workers podem variar ao transferir o projeto.
    O número de épocas continua fixo pois determina o scheduler cosseno.
    """
    for section in ("domain", "split", "model", "fold", "n_static_channels",
                    "static_channel_names",
                    "label_contract_id", "smoke_limits"):
        if saved.get(section) != current.get(section):
            raise ValueError(f"Contrato de retomada diverge em {section}")
    for section, ignored in (("data", {"cache_bytes"}),
                             ("train", {"num_workers", "amp_dtype"})):
        a = {k: v for k, v in saved.get(section, {}).items() if k not in ignored}
        b = {k: v for k, v in current[section].items() if k not in ignored}
        if a != b:
            raise ValueError(f"Contrato de retomada diverge em {section}; "
                             "mantenha batch, acumulação, épocas e hiperparâmetros originais")


def barrier(world_size: int) -> None:
    if world_size > 1:
        dist.barrier()


def build_scheduler(optimizer, total_steps: int, cfg):
    warmup = max(1, int(total_steps * cfg.train.warmup_fraction))
    floor = cfg.train.min_lr / cfg.train.learning_rate

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return step / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def to_device(batch: dict, device: str) -> dict:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
            for k, v in batch.items()}


@torch.no_grad()
def validate(model, loader, loss_fn, cfg, device: str,
             max_batches: int | None = None) -> dict:
    """Validação probabilística; chamada com pesos EMA no rank 0."""
    model.eval()
    acc = MetricAccumulator(leads=tuple(cfg.data.lead_days),
                            thresholds=EXCEEDANCE_THRESHOLDS_MM)
    total_loss, count = 0.0, 0
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        batch = to_device(batch, device)
        with amp_context(cfg, device):
            raw = model(batch)
        # CDF Gamma, log-likelihood e pesos espaciais usam FP32, fora do AMP.
        loss, _ = loss_fn(raw.float(), batch)
        distn = RainDistribution(raw.float(), cfg.model.mixture_components,
                                 cfg.model.mixture_family)
        acc.update(distn, batch["y_rain_mm"].unsqueeze(2).float(),
                   batch["regional_weights"].float(), valid=batch["target_valid"])
        total_loss += float(loss)
        count += 1
    summary = acc.summary()
    if count == 0:
        raise RuntimeError("Validação sem batches; revise split/embargo/limites")
    if summary["n_valid"] == 0 or not np.isfinite(summary["crps"]):
        raise RuntimeError("Validação sem alvos válidos/CRPS finito; não selecionar pesos com este resultado")
    summary["loss"] = total_loss / max(count, 1)
    summary["val_loss"] = summary["loss"]
    summary["val_crps"] = summary["crps"]
    return summary


def reduce_training_metrics(running: dict[str, float], samples: int,
                            device: str, world_size: int) -> dict[str, float]:
    keys = sorted(running)
    values = [running[k] for k in keys] + [float(samples)]
    tensor = torch.tensor(values, dtype=torch.float64, device=device)
    if world_size > 1:
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    denom = max(float(tensor[-1]), 1.0)
    return {f"train_{key}": float(tensor[i]) / denom for i, key in enumerate(keys)}


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Treino da rede acoplada oceano-atmosfera")
    ap.add_argument("--env-mode", choices=["local", "cluster"], default=None)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--runs-root", default=None)
    ap.add_argument("--fold", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--cache-bytes", type=int, default=None)
    ap.add_argument("--accumulation-steps", type=int, default=None)
    ap.add_argument("--precision", choices=["bf16", "fp16", "off"], default=None)
    ap.add_argument("--history-days", type=int, default=None)
    ap.add_argument("--no-ocean", action="store_true")
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--no-recurrence", action="store_true")
    ap.add_argument("--resume", default=None, help="'last' ou caminho de checkpoint")
    ap.add_argument("--stats", default=None)
    ap.add_argument("--limit-train-batches", type=int, default=None)
    ap.add_argument("--limit-val-batches", type=int, default=None)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--allow-provisional-artifacts", action="store_true",
                    help="somente desenvolvimento: permite inventário quick/lsm/orografia ausentes")
    return ap.parse_args(argv)


def main() -> int:
    args = parse_args()
    cfg = get_config(args.env_mode, args.data_root, args.runs_root)

    overrides = {}
    train_overrides = {"epochs": args.epochs, "batch_size": args.batch_size,
                       "num_workers": args.num_workers,
                       "accumulation_steps": args.accumulation_steps,
                       "amp_dtype": args.precision}
    if any(v is not None for v in train_overrides.values()):
        values = asdict(cfg.train)
        values.update({k: v for k, v in train_overrides.items() if v is not None})
        overrides["train"] = type(cfg.train)(**values)
    if args.history_days is not None or args.cache_bytes is not None:
        values = asdict(cfg.data)
        if args.history_days is not None:
            values["history_days"] = args.history_days
        if args.cache_bytes is not None:
            values["cache_bytes"] = args.cache_bytes
        overrides["data"] = type(cfg.data)(**values)
    if args.no_ocean or args.no_graph or args.no_recurrence:
        values = asdict(cfg.model)
        values.update(use_ocean=not args.no_ocean, use_graph=not args.no_graph,
                      use_recurrence=not args.no_recurrence)
        overrides["model"] = type(cfg.model)(**values)
    if overrides:
        cfg = cfg.with_(**overrides).validate()
    for limit in (args.limit_train_batches, args.limit_val_batches):
        if limit is not None and limit < 1:
            raise ValueError("Limites de batches devem ser >= 1")

    if not 0 <= args.fold < len(cfg.split.folds):
        raise ValueError(f"fold {args.fold} fora de 0..{len(cfg.split.folds)-1}")

    cfg.paths.ensure()
    rank, world_size, local_rank, device = setup_distributed(cfg)
    is_main = rank == 0
    set_seed(cfg.train.seed + rank)

    tr_lo, tr_hi, va_lo, va_hi = cfg.split.folds[args.fold]
    train_years = list(range(tr_lo, tr_hi + 1))
    val_years = list(range(va_lo, va_hi + 1))
    run_name = args.run_name or f"fold{args.fold}_{'ocean' if cfg.model.use_ocean else 'noocean'}"
    if Path(run_name).name != run_name or run_name in (".", ".."):
        raise ValueError("--run-name deve ser um nome simples, sem diretórios")
    run_dir = cfg.paths.checkpoints / run_name
    resume_path = resolve_run_checkpoint(run_dir, args.resume)
    if not args.resume and (cfg.paths.logs / f"{run_name}.jsonl").exists():
        raise FileExistsError(f"Log já existe para {run_name}; use outro --run-name")
    if is_main:
        print(f"[config] ENV_MODE={cfg.env_mode} device={device} ranks={world_size}")
        print(f"[config] dados={cfg.paths.data_root}\n[config] saídas={run_dir}")
        print(f"[split ] treino {tr_lo}-{tr_hi} | validação {va_lo}-{va_hi} | "
              f"calibração {cfg.split.calibration_years} | teste cego {cfg.split.blind_test_years}")
    barrier(world_size)

    # Um único processo constrói artefatos; os demais apenas leem o resultado.
    if is_main:
        build_evaluation_masks(cfg)
    barrier(world_size)
    masks = build_evaluation_masks(cfg)
    provisional = []
    if masks.ids["INVENTORY_ID"] == "inventory:missing":
        provisional.append("inventário ausente")
    elif masks.ids["inventory_inspection"] not in {"full", "metadata_full"}:
        provisional.append("inventário não é full")
    if masks.ids["landmask_provisional"]:
        provisional.append("lsm oficial ausente")
    if masks.ids["OROGRAPHY_ID"] == "orography:missing":
        provisional.append("orografia ausente")
    if masks.ids.get("rmr_provisional", True):
        provisional.append("recorte RMR administrativo oficial ausente")
    if not masks.ids.get("invariants_verified", False):
        provisional.append("invariantes sem registro/proveniência verificados")
    frozen = cfg.paths.artifacts_root / "masks" / "evaluation.npz"
    if frozen.exists():
        verify_frozen_masks(cfg, masks)
    else:
        provisional.append("domínio não congelado; execute scripts/build_masks.py")
    if provisional and not args.allow_provisional_artifacts:
        raise SystemExit(
            "Artefatos finais incompletos: " + ", ".join(provisional) + ".\n"
            "Construa inventário full e instale lsm/orografia; para smoke test use "
            "--allow-provisional-artifacts.")

    fold_stats = resolve_stats_path(cfg, args.fold, args.stats)
    if is_main and not fold_stats.exists():
        print("[stats ] calculando exclusivamente nos anos de treino…", flush=True)
        build_normalizer(cfg, train_years, year_stride=1).save(fold_stats)
    barrier(world_size)
    normalizer = Normalizer.load(fold_stats)
    normalizer.validate_contract(cfg, train_years,
                                 allow_provisional=args.allow_provisional_artifacts)

    train_loader, train_ds, train_sampler = build_dataloader(
        cfg, train_years, normalizer, masks, train=True,
        embargo_days=cfg.split.embargo_days, rank=rank, world_size=world_size)
    val_loader = None
    if is_main:
        val_loader, _, _ = build_dataloader(
            cfg, val_years, normalizer, masks, train=False,
            embargo_days=cfg.split.embargo_days, rank=0, world_size=1)
        print(f"[dados ] treino total={len(train_ds)} | batches/rank={len(train_sampler)} | "
              f"validação={len(val_loader.dataset)}")

    n_static = int(train_ds.static.shape[0])
    channel_names = list(train_ds.static_channel_names)
    validate_static_channels({"static_channel_names": channel_names,
                              "n_static_channels": n_static}, channel_names, n_static)
    base_model = build_model(cfg, len(ATMO_CHANNELS), len(OCEAN_CHANNELS),
                             n_static, cfg.domain.target_slice_within_context())
    param_count = base_model.param_count
    base_model.to(device)
    model = (DDP(base_model, device_ids=[local_rank] if device.startswith("cuda") else None,
                 output_device=local_rank if device.startswith("cuda") else None,
                 broadcast_buffers=False)
             if world_size > 1 else base_model)
    if is_main:
        print(f"[modelo] {param_count['total']/1e6:.1f} M parâmetros | "
              f"oceano={cfg.model.use_ocean} grafo={cfg.model.use_graph} "
              f"recorrência={cfg.model.use_recurrence}")

    loss_fn = ForecastLoss(cfg, EXCEEDANCE_THRESHOLDS_MM).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.learning_rate,
                                  betas=cfg.train.betas, weight_decay=cfg.train.weight_decay)
    optimizer_steps = math.ceil(max(1, len(train_sampler)) / cfg.train.accumulation_steps)
    if len(train_sampler) == 0:
        raise RuntimeError("Treino sem batches; revise split/embargo/batch-size")
    if args.limit_train_batches is not None:
        optimizer_steps = math.ceil(min(len(train_sampler), args.limit_train_batches)
                                    / cfg.train.accumulation_steps)
    scheduler = build_scheduler(optimizer, optimizer_steps * cfg.train.epochs, cfg)
    scaler = (torch.amp.GradScaler("cuda")
              if device.startswith("cuda") and cfg.train.amp_dtype == "fp16" else None)
    ema = ExponentialMovingAverage(model, cfg.train.ema_decay)
    manager = CheckpointManager(
        run_dir, keep_last=cfg.train.keep_last_checkpoints,
        monitor=cfg.train.monitor_metric, mode=cfg.train.monitor_mode,
        data_ids={**masks.ids, "STATS_ID": normalizer.stats_id,
                  "LABEL_CONTRACT_ID": RAIN_DISTRIBUTION_CONTRACT})
    config_dict = {"env_mode": cfg.env_mode, "domain": asdict(cfg.domain),
                   "data": asdict(cfg.data), "model": asdict(cfg.model),
                   "split": asdict(cfg.split),
                   "train": asdict(cfg.train), "fold": args.fold,
                   "n_static_channels": n_static,
                   "static_channel_names": channel_names,
                   "label_contract_id": RAIN_DISTRIBUTION_CONTRACT,
                   "smoke_limits": {"train": args.limit_train_batches,
                                    "validation": args.limit_val_batches}}

    start_epoch = global_step = 0
    epochs_without_improvement = 0
    if resume_path is not None:
        header = read_verified_checkpoint(resume_path)
        validate_resume_contract(header.get("config", {}), config_dict)
        payload = manager.load(resume_path, model=model, optimizer=optimizer,
                               scheduler=scheduler, scaler=scaler, ema=ema)
        start_epoch, global_step = payload["epoch"] + 1, payload["global_step"]
        epochs_without_improvement = int(payload["training_state"]["epochs_without_improvement"])
        print(f"[resume] {resume_path.name}: próxima época {start_epoch}, passo {global_step}; "
              "trabalho após a última época completa será refeito")
    guard = PreemptionGuard()
    log_path = cfg.paths.logs / f"{run_name}.jsonl"
    from oceanatmo.reporting import print_training_panel, write_report, json_safe
    record = payload.get("metrics", {}) if resume_path is not None else {}
    status = "completed"

    for epoch in range(start_epoch, cfg.train.epochs):
        if epochs_without_improvement >= cfg.train.early_stopping_patience:
            print("[parada] checkpoint já atingiu a paciência de early stopping")
            status = "early_stopped"
            break
        train_sampler.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running: dict[str, float] = {}
        processed = 0
        started = time.time()
        total_batches = len(train_sampler)
        if args.limit_train_batches is not None:
            total_batches = min(total_batches, args.limit_train_batches)

        for step, batch in enumerate(train_loader):
            if step >= total_batches:
                break
            group_start = (step // cfg.train.accumulation_steps) * cfg.train.accumulation_steps
            group_end = min(group_start + cfg.train.accumulation_steps, total_batches)
            group_size = max(1, group_end - group_start)
            should_step = step + 1 == group_end
            sync = (model.no_sync() if world_size > 1 and not should_step else nullcontext())
            with sync:
                batch = to_device(batch, device)
                with amp_context(cfg, device):
                    raw = model(batch, use_checkpoint=args.grad_checkpoint)
                loss, parts = loss_fn(raw.float(), batch)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Loss não finita; checkpoint anterior preservado")
                scaled_loss = loss / group_size
                if scaler is not None:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

            if should_step:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip_norm,
                                                error_if_nonfinite=scaler is None)
                optimizer_updated = True
                if scaler is not None:
                    previous_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer_updated = scaler.get_scale() >= previous_scale
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if optimizer_updated:
                    scheduler.step()
                    ema.update(model)
                    global_step += 1
                periodic = (optimizer_updated
                            and global_step % cfg.train.checkpoint_every_steps == 0)
                if is_main and (periodic or guard.triggered):
                    manager.save(model=model, optimizer=optimizer, scheduler=scheduler,
                                 scaler=scaler, ema=ema, epoch=epoch,
                                 global_step=global_step, metrics=running,
                                 config_dict=config_dict, sampler_epoch=epoch,
                                 tag=f"step_{global_step:012d}", epoch_complete=False,
                                 training_state={
                                     "epochs_without_improvement": epochs_without_improvement,
                                     "completed_batches_diagnostic_only": step + 1,
                                     "signal": guard.signal_number})
                if guard.triggered:
                    print("[preempção] snapshot parcial salvo no limite do otimizador. "
                          "last.pt permanece na última época completa; a primeira época "
                          "incompleta ainda não tem checkpoint retomável.", flush=True)
                    guard.close()
                    panel = print_training_panel(cfg, checkpoint_dir=run_dir,
                        best_value=manager.best_value, last_record=record,
                        data_ids=manager.data_ids, param_count=param_count, status="interrupted")
                    write_report(cfg.paths.logs / f"{run_name}_summary.json", panel)
                    return 3

            for key, value in parts.items():
                running[key] = running.get(key, 0.0) + float(value)
            processed += 1
            if is_main and step % 50 == 0:
                print(f"  época {epoch:3d} passo {step:5d} | loss {parts['loss']:.4f} "
                      f"nll {parts['nll']:.4f} | lr {scheduler.get_last_lr()[0]:.2e}",
                      flush=True)

        train_metrics = reduce_training_metrics(running, processed, device, world_size)
        barrier(world_size)
        stop = False
        if is_main:
            assert val_loader is not None
            with ema.average_parameters(unwrap_model(model)) as ema_model:
                val_metrics = validate(ema_model, val_loader, loss_fn, cfg, device,
                                       args.limit_val_batches)
            monitor = val_metrics.get(cfg.train.monitor_metric, val_metrics["loss"])
            record = {
                "epoch": epoch, "seconds": round(time.time() - started, 1), **train_metrics,
                "val_loss": val_metrics["loss"], "val_crps": val_metrics["crps"],
                "val_mae_mm": val_metrics["mae_mm"], "val_rmse_mm": val_metrics["rmse_mm"],
                "csi_D0_1mm": val_metrics["grid"].get("D+0|>=1mm", {}).get("csi"),
                "csi_D8_1mm": val_metrics["grid"].get("D+8|>=1mm", {}).get("csi"),
                "validation_metrics": val_metrics,
                "training_samples": len(train_ds), "validation_samples": len(val_loader.dataset),
                "optimizer_lr": scheduler.get_last_lr()[0],
                "fold": args.fold, "global_step": global_step,
                "limited_run": args.limit_train_batches is not None or args.limit_val_batches is not None,
                "provisional_artifacts": provisional,
            }
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(json_safe(record), ensure_ascii=False, allow_nan=False) + "\n")
            print(f"[época {epoch:3d}] CRPS={record['val_crps']:.4f} "
                  f"MAE={record['val_mae_mm']:.3f} mm | {record['seconds']}s")
            improved = manager.maybe_save_best(
                # O contador persistido já corresponde ao resultado desta validação.
                monitor, model=model, optimizer=optimizer, scheduler=scheduler,
                scaler=scaler, ema=ema, epoch=epoch, global_step=global_step,
                metrics=record, config_dict=config_dict, sampler_epoch=epoch,
                epoch_complete=True,
                training_state={"epochs_without_improvement": 0})
            epochs_without_improvement = 0 if improved else epochs_without_improvement + 1
            # `last` é gravado depois da decisão de melhor para carregar o
            # best_value atualizado numa retomada.
            manager.save(model=model, optimizer=optimizer, scheduler=scheduler,
                         scaler=scaler, ema=ema, epoch=epoch, global_step=global_step,
                         metrics=record, config_dict=config_dict,
                         sampler_epoch=epoch, tag="last", epoch_complete=True,
                         training_state={"epochs_without_improvement": epochs_without_improvement})
            stop = epochs_without_improvement >= cfg.train.early_stopping_patience
            if improved:
                print(f"          melhor {cfg.train.monitor_metric}={monitor:.5f}")
            if stop:
                print(f"[parada ] sem melhora há {epochs_without_improvement} épocas")

        if world_size > 1:
            flag = torch.tensor([int(stop)], device=device, dtype=torch.int32)
            dist.broadcast(flag, src=0)
            stop = bool(flag.item())
        if stop or guard.triggered:
            status = "early_stopped" if stop else "interrupted"
            break

    if is_main:
        print(f"[fim   ] melhor {cfg.train.monitor_metric}={manager.best_value:.5f}")
        print(f"[fim   ] checkpoints em {run_dir}")
        panel = print_training_panel(cfg, checkpoint_dir=run_dir, best_value=manager.best_value,
            last_record=record, data_ids=manager.data_ids, param_count=param_count, status=status)
        write_report(cfg.paths.logs / f"{run_name}_summary.json", panel)
    barrier(world_size)
    if world_size > 1:
        dist.destroy_process_group()
    guard.close()
    return 3 if status == "interrupted" else 0


if __name__ == "__main__":
    raise SystemExit(main())
