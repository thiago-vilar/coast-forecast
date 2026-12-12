#!/usr/bin/env python3
"""Mede VRAM/tempo no device atual; execute só em recurso autorizado.

Dados sintéticos, sem leitura Zarr. Não estima sozinho o custo de I/O ou habilidade.
Não faz SSH nem solicita alocação. CPU exige --allow-cpu explicitamente.
"""
import argparse
from dataclasses import replace
from pathlib import Path
import sys
import time
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import get_config, ATMO_CHANNELS, OCEAN_CHANNELS
from oceanatmo.model import build_model
from oceanatmo.data_loader import static_channel_names
from oceanatmo.losses import ForecastLoss
from oceanatmo.reporting import write_report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--precision", choices=["bf16", "fp16", "off"], default="bf16")
    ap.add_argument("--out", type=Path, default=Path("runs/logs/benchmark.json"))
    args = ap.parse_args()
    if args.steps < 2:
        ap.error("steps >=2; o primeiro passo é aquecimento")
    if not torch.cuda.is_available() and not args.allow_cpu:
        ap.error("CUDA indisponível. Não simular certificação de GPU; --allow-cpu mede somente CPU")
    cfg = get_config(require_data=False)
    cfg = cfg.with_(train=replace(cfg.train, amp_dtype=args.precision))
    from train import setup_distributed, amp_context
    _, _, _, device = setup_distributed(cfg)
    n_static = len(static_channel_names(cfg))
    model = build_model(cfg, len(ATMO_CHANNELS), len(OCEAN_CHANNELS), n_static,
                         cfg.domain.target_slice_within_context()).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.learning_rate)
    from oceanatmo.checkpoint import ExponentialMovingAverage
    ema = ExponentialMovingAverage(model, cfg.train.ema_decay)
    scaler = torch.amp.GradScaler("cuda") if device.startswith("cuda") and args.precision == "fp16" else None
    from config import EXCEEDANCE_THRESHOLDS_MM
    loss_fn = ForecastLoss(cfg, EXCEEDANCE_THRESHOLDS_MM)
    h,w = cfg.domain.context_shape(); ht,wt = cfg.domain.target_shape()
    def rand(*shape):
        return torch.randn(*shape, device=device)
    batch = {"x_fast": rand(1,cfg.data.history_days,25,h,w),
             "x_slow": rand(1,(cfg.data.slow_days-cfg.data.history_days)//cfg.data.slow_block_days,25,h,w),
             "x_ocean": rand(1,cfg.data.ocean_months,5,h,w), "x_static": rand(1,n_static,h,w),
             "calendar": rand(1,4), "ocean_age_days": torch.ones(1,cfg.data.ocean_months,device=device),
             "ocean_input_mask": torch.ones(1,1,h,w,device=device),
             "y_rain_mm": torch.rand(1,len(cfg.data.lead_days),ht,wt,device=device)*60,
             "target_valid": torch.ones(1,len(cfg.data.lead_days),ht,wt,device=device),
             "regional_weights": torch.ones(1,ht,wt,device=device),
             "land_fraction": torch.ones(1,ht,wt,device=device),
             "rmr_weights": torch.ones(1,ht,wt,device=device)}
    times=[]
    try:
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        for step in range(args.steps):
            if device.startswith("cuda"): torch.cuda.synchronize()
            start = time.perf_counter()
            with amp_context(cfg, device): raw = model(batch, use_checkpoint=True)
            loss,_ = loss_fn(raw.float(),batch)
            if scaler:
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            else:
                loss.backward(); opt.step()
            opt.zero_grad(set_to_none=True)
            ema.update(model)
            if device.startswith("cuda"): torch.cuda.synchronize()
            times.append(time.perf_counter()-start)
            print(f"passo {step+1}/{args.steps}: {times[-1]:.3f}s", flush=True)
        report={"ok":True,"device":device,"precision":args.precision,"seconds_per_sample":sum(times[1:])/len(times[1:]),
                "warmup_seconds":times[0],"peak_allocated_bytes":torch.cuda.max_memory_allocated() if device.startswith("cuda") else None,
                "includes_zarr_io":False,"includes_validation":False,"includes_ema":True,
                "note":"microbatch1+checkpoint, update AdamW por passo; acrescente I/O, acumulacao e validacao para estimar treino"}
    except torch.cuda.OutOfMemoryError as exc:
        report={"ok":False,"error":"CUDA out of memory","detail":str(exc),"device":device}
    write_report(args.out,report)
    print(report)
    return 0 if report['ok'] else 2


if __name__ == "__main__":
    raise SystemExit(main())
