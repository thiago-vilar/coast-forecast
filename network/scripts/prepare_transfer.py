#!/usr/bin/env python3
"""Confere a pasta integral para transferência direta; não cria cópias nem arquivos compactados."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from config import get_config
from scripts.preflight import check


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--env-mode", choices=["local", "cluster"], default="local")
    ap.add_argument("--data-root", help="caminho da base local")
    ap.add_argument("--fold", type=int, default=8)
    ap.add_argument("--check-metadata", action="store_true")
    args = ap.parse_args(argv)
    if args.check_metadata and (not args.data_root or not Path(args.data_root).is_dir()):
        ap.error("--check-metadata exige --data-root existente")
    cfg = get_config(args.env_mode, data_root=args.data_root, require_data=False)
    report = check(cfg, "transfer", args.fold, check_metadata=args.check_metadata)
    if not report["ok"]:
        for error in report["errors"]:
            print("[PENDENCIA] " + error)
        return 2
    print("PASTA PRONTA PARA TRANSFERIR: " + str(ROOT))
    print("LSM, orografia, geometria RMR, inventário e máscaras: verificados.")
    if report["artifacts"]["stats_pending"]:
        print("Normalização final: será gerada no cluster por scripts/run_cluster.py.")
    print("Envie a pasta deep_learning_forecast inteira, incluindo .env e artifacts; consulte PASSOS.md.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
