#!/usr/bin/env python3
"""Confere a entrega, conclui normalização e executa treino/avaliação no cluster."""
from __future__ import annotations

import argparse
from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from config import get_config
from oceanatmo.reporting import write_report
from scripts.preflight import check


def run(command):
    print("$ " + subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--fold", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--data-root", default="/path/to/data_zarr")
    ap.add_argument("--precision", choices=["bf16", "fp16", "off"], default="bf16")
    ap.add_argument("--resume", nargs="?", const="last", default=None,
                    help="last ou checkpoint da mesma execução; omitir na primeira vez")
    ap.add_argument("--dry-run", action="store_true", help="mostra etapas sem executar")
    args = ap.parse_args(argv)
    if (Path(args.run_name).name != args.run_name or args.run_name in (".", "..")
            or "\\" in args.run_name or not args.run_name):
        ap.error("run-name deve ser um nome sem diretórios")
    cfg = get_config("cluster", data_root=args.data_root, require_data=False)
    cfg = cfg.with_(train=replace(cfg.train, amp_dtype=args.precision))
    if not 0 <= args.fold < len(cfg.split.folds) or args.epochs < 1:
        ap.error("fold inválido ou epochs menor que 1")
    common = ["--env-mode", "cluster", "--data-root", args.data_root]
    stats_cmd = [sys.executable, "-u", "scripts/build_stats.py", *common, "--fold", str(args.fold)]
    train_cmd = [sys.executable, "-u", "run_pipeline.py", *common, "--run-name", args.run_name,
                 "--fold", str(args.fold), "--epochs", str(args.epochs), "--precision", args.precision]
    if args.resume:
        train_cmd += ["--resume", args.resume]
    if args.dry_run:
        print("1. Conferir CUDA, inventário/metadados e invariantes/máscaras da entrega.")
        print("2. Se stats finais ausentes: " + subprocess.list2cmdline(stats_cmd))
        print("3. Preflight de treino: exige stats finais válidas para a dobra.")
        print("4. " + subprocess.list2cmdline(train_cmd))
        return 0
    cfg.paths.ensure()
    try:
        # Falhar antes do cálculo de estatísticas, não horas depois no treino.
        from train import resolve_run_checkpoint
        resolve_run_checkpoint(cfg.paths.checkpoints / args.run_name, args.resume)
        if not args.resume and (cfg.paths.logs / f"{args.run_name}.jsonl").exists():
            raise FileExistsError(f"execução {args.run_name} já tem log; use --resume last se houver época completa")
        for stage in ("transfer", "train"):
            print(f"[cluster] conferindo {stage}", flush=True)
            report = check(cfg, stage, args.fold, require_cuda=True,
                           check_metadata=stage == "transfer")
            write_report(cfg.paths.logs / f"{args.run_name}_preflight_{stage}.json", report)
            if not report["ok"]:
                for error in report["errors"]:
                    print("[PENDENCIA] " + error, flush=True)
                return 2
            if stage == "transfer":
                if report["artifacts"]["stats_pending"]:
                    print("[cluster] gerando normalização final nos anos de treino da dobra", flush=True)
                    run(stats_cmd)
                else:
                    print("[cluster] normalização final já válida; reutilizando", flush=True)
        run(train_cmd)
    except subprocess.CalledProcessError as exc:
        print(f"[INTERROMPIDO] etapa falhou com código {exc.returncode}; confira o log.", flush=True)
        return exc.returncode if exc.returncode > 0 else 1
    except (OSError, ValueError, KeyError) as exc:
        print(f"[PENDENCIA] {exc}", flush=True)
        return 2
    print("[CONCLUIDO] normalização, treino e avaliação da validação concluídos.", flush=True)
    print(f"Resultados: {cfg.paths.logs}; checkpoints: {cfg.paths.checkpoints / args.run_name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
