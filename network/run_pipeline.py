#!/usr/bin/env python3
"""Treino -> avaliação do melhor checkpoint -> painel consolidado.

Execute somente dentro de uma alocação autorizada. Não contém SSH, download ou
submissão a scheduler. Teste cego é opt-in; não é usado no early stopping.
"""
from __future__ import annotations
import argparse
import datetime as dt
import json
from pathlib import Path
import subprocess
import sys
import time
from config import get_config
from oceanatmo.reporting import (print_technical_panel, print_metrics_panel, rows, section, write_report)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--env-mode", choices=["local", "cluster"])
    ap.add_argument("--data-root")
    ap.add_argument("--runs-root")
    ap.add_argument("--fold", type=int, default=8)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--precision", choices=["bf16", "fp16", "off"], default="bf16")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--with-blind-test", action="store_true",
                    help="confirma abertura explícita do teste cego após congelar o protocolo")
    ap.add_argument("--evaluate-training-set", action="store_true", help="avalia também o treino com o melhor peso, custo adicional")
    ap.add_argument("--allow-provisional-artifacts", action="store_true", help="diagnóstico, não resultado final")
    ap.add_argument("--skip-climatology", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="apenas imprime etapas, não executa treino")
    args = ap.parse_args(argv)
    cfg = get_config(args.env_mode, args.data_root, args.runs_root, require_data=False)
    if not 0 <= args.fold < len(cfg.split.folds):
        ap.error("fold inválido")
    if Path(args.run_name).name != args.run_name or args.run_name in (".", ".."):
        ap.error("run-name deve ser um nome, sem diretórios")
    common = []
    for flag, value in (("--env-mode", args.env_mode), ("--data-root", args.data_root), ("--runs-root", args.runs_root)):
        if value is not None:
            common += [flag, value]
    train_cmd = [sys.executable, "-u", "train.py", *common, "--fold", str(args.fold),
                 "--run-name", args.run_name, "--epochs", str(args.epochs), "--batch-size", "1",
                 "--accumulation-steps", "16", "--num-workers", "0", "--grad-checkpoint",
                 "--precision", args.precision]
    if args.resume:
        train_cmd += ["--resume", args.resume]
    if args.allow_provisional_artifacts:
        train_cmd += ["--allow-provisional-artifacts"]
    checkpoint = cfg.paths.checkpoints / args.run_name / f"best_{cfg.train.monitor_metric}.pt"
    tr_lo, tr_hi, va_lo, va_hi = cfg.split.folds[args.fold]
    phases = []
    if args.evaluate_training_set:
        phases.append(("training_set", tr_lo, tr_hi))
    phases.append(("validation", va_lo, va_hi))
    if args.with_blind_test:
        phases.append(("blind_test", *cfg.split.blind_test_years))
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    commands = [("training", train_cmd, None)]
    for name, lo, hi in phases:
        out = cfg.paths.logs / f"{args.run_name}_{name}_{stamp}.json"
        cmd = [sys.executable, "-u", "evaluate.py", *common, "--checkpoint", str(checkpoint),
               "--years", str(lo), str(hi), "--out", str(out)]
        if name == "blind_test":
            cmd += ["--i-am-opening-the-blind-test"]
        if name == "training_set":
            cmd += ["--in-sample", "--skip-climatology", "--skip-cutoff-scan"]
        elif args.skip_climatology:
            cmd += ["--skip-climatology"]
        commands.append((name, cmd, out))
    if args.dry_run:
        for name, command, _ in commands:
            print(name + ": " + subprocess.list2cmdline(command))
        print("Nenhuma etapa executada. Sem SSH ou submissão de job.")
        return 0
    started = time.perf_counter()
    reports = {}
    for name, command, out in commands:
        section("ETAPA: " + name.upper())
        result = subprocess.run(command, cwd=cfg.paths.project_root, check=False)
        if result.returncode:
            print(f"Etapa {name} terminou com código {result.returncode}; etapas seguintes NÃO executadas.")
            return result.returncode
        if out is not None:
            reports[name] = json.loads(out.read_text(encoding="utf-8"))
    from oceanatmo.checkpoint import read_verified_checkpoint
    from config import restore_checkpoint_config
    saved = read_verified_checkpoint(checkpoint)
    actual_cfg = restore_checkpoint_config(cfg, saved["config"])
    print_technical_panel(actual_cfg)
    section("PAINEL CONSOLIDADO | PESO SELECIONADO APENAS NA VALIDACAO")
    rows([("Checkpoint", checkpoint), ("Epoca selecionada", saved["epoch"]),
          ("Duracao medida (s)", round(time.perf_counter() - started, 1)),
          ("Teste cego", "EXECUTADO por solicitacao explicita" if args.with_blind_test else "NAO EXECUTADO"),
          ("Avaliacao do treino", "EXECUTADA, nao representa generalizacao" if args.evaluate_training_set else "nao solicitada; loss online no resumo do treino"),
          ("Calibracao", "p*=0.5 na validacao; 2020-2021 usados somente para avaliar anos posteriores")])
    for phase, report in reports.items():
        for domain in ("regional", "rmr"):
            print_metrics_panel(report[domain]["model"], f"{phase.upper()} | {domain.upper()} | MELHOR EMA")
    write_report(cfg.paths.logs / f"{args.run_name}_pipeline_{stamp}.json",
                 {"checkpoint": str(checkpoint), "reports": reports,
                  "training": saved["metrics"], "blind_test_executed": args.with_blind_test,
                  "seconds": time.perf_counter() - started})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
