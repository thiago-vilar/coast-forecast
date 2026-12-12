#!/usr/bin/env python3
"""Verifica a pasta e seus artefatos; treino exige também a normalização final."""
from __future__ import annotations
import argparse
import importlib.metadata
import os
from pathlib import Path
import platform
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import get_config
from oceanatmo.reporting import write_report, section, rows


def check(cfg, stage="transfer", fold=8, require_cuda=False, check_metadata=False):
    errors, warnings = [], []
    report = {"stage": stage, "python": platform.python_version(), "platform": platform.platform(),
              "profile": cfg.env_mode, "data_root": str(cfg.paths.data_root),
              "artifacts_root": str(cfg.paths.artifacts_root), "runs_root": str(cfg.paths.runs_root)}
    report["versions"] = {}
    if sys.version_info < (3, 10):
        errors.append("Python 3.10 ou posterior é obrigatório")
    for package in ("torch", "numpy", "numcodecs", "shapely"):
        try:
            report["versions"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            errors.append(f"dependência ausente: {package}")
    try:
        import torch
        import numpy as np
        from numcodecs import Zstd
        probe = np.array([1., 2.], dtype=np.float32)
        if not np.array_equal(torch.from_numpy(probe).numpy(), probe):
            raise RuntimeError("interoperabilidade NumPy/PyTorch inválida")
        codec = Zstd()
        if codec.decode(codec.encode(probe.tobytes())) != probe.tobytes():
            raise RuntimeError("codec Zstd inválido")
        report["cuda_available"] = torch.cuda.is_available()
        if require_cuda and not torch.cuda.is_available():
            errors.append("CUDA não disponível no ambiente deste processo")
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            report["gpu"] = {"name": props.name, "memory_bytes": props.total_memory,
                              "bf16_supported": torch.cuda.is_bf16_supported()}
            if require_cuda and cfg.train.amp_dtype == "bf16" and not torch.cuda.is_bf16_supported():
                errors.append("GPU sem suporte BF16; escolha --precision fp16 na conferência e execução")
        if require_cuda and torch.cuda.is_available():
            probe_gpu = torch.ones(2, device="cuda", requires_grad=True)
            (probe_gpu.square().sum()).backward()
            if not torch.isfinite(torch.special.gammainc(probe_gpu.detach(), probe_gpu.detach())).all():
                raise RuntimeError("operação Gamma CUDA inválida")
            torch.cuda.synchronize()
        report["runtime_probe"] = "numpy_torch_zstd_ok"
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        report["cuda_available"] = False
        errors.append(f"falha na verificação funcional das dependências: {exc}")
    if os.environ.get("WORLD_SIZE", "1") != "1":
        errors.append("DDP bloqueado nesta versão; use um processo/uma GPU")
    if stage in {"transfer", "train"}:
        if stage == "train" and not cfg.paths.data_root.is_dir():
            errors.append("diretório Zarr ausente no ambiente atual")
        try:
            from oceanatmo.deployment import verify_bundle
            bundle = verify_bundle(cfg, fold, require_stats=stage == "train",
                                   check_metadata=check_metadata)
            report["artifacts"] = bundle
            report["inventory_id"], report["stats_id"] = bundle["inventory_id"], bundle["stats_id"]
            if bundle["stats_pending"]:
                warnings.append(f"normalização da dobra {fold} será gerada no cluster antes do treino")
            warnings.append("inventário verifica metadados/eixos, não o conteúdo integral dos chunks")
        except (OSError, ValueError, KeyError, ImportError, IndexError) as exc:
            errors.append(f"artefatos da dobra {fold}: {exc}")
    report.update(ok=not errors, errors=errors, warnings=warnings)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["transfer", "train"], default="transfer")
    ap.add_argument("--env-mode", choices=["local", "cluster"])
    ap.add_argument("--data-root")
    ap.add_argument("--fold", type=int, default=8)
    ap.add_argument("--require-cuda", action="store_true")
    ap.add_argument("--precision", choices=["bf16", "fp16", "off"], default="bf16")
    ap.add_argument("--check-metadata", action="store_true")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    cfg = get_config(args.env_mode, args.data_root, require_data=False)
    from dataclasses import replace
    cfg = cfg.with_(train=replace(cfg.train, amp_dtype=args.precision))
    report = check(cfg, args.stage, args.fold, args.require_cuda, args.check_metadata)
    section(f"PRE-FLIGHT {args.stage.upper()} | {'OK' if report['ok'] else 'PENDENCIAS'}")
    rows([(key, value) for key, value in report.items() if key not in ("warnings", "errors")])
    for error in report["errors"]:
        print("[PENDENCIA] " + error)
    for warning in report["warnings"]:
        print("[AVISO] " + warning)
    if args.out:
        write_report(args.out, report)
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
