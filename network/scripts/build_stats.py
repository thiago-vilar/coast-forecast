#!/usr/bin/env python3
"""Gera as estatísticas de normalização de uma dobra.

Rode antes do treino para não pagar a varredura dentro do laço. As estatísticas
usam **somente** os anos de treino da dobra; o ``STATS_ID`` registra quais.

    python scripts/build_stats.py --fold 0
    python scripts/build_stats.py --fold 0 --year-stride 4 --allow-provisional
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import get_config
from oceanatmo.normalization import build_normalizer


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-mode", default=None, choices=["local", "cluster"])
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--year-stride", type=int, default=1)
    ap.add_argument("--allow-provisional", action="store_true",
                    help="permite estatísticas de diagnóstico com anos subamostrados")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = get_config(args.env_mode, args.data_root)
    if not 0 <= args.fold < len(cfg.split.folds):
        ap.error(f"fold deve estar entre 0 e {len(cfg.split.folds) - 1}")
    if args.year_stride < 1:
        ap.error("year-stride deve ser >= 1")
    if args.year_stride != 1 and not args.allow_provisional:
        ap.error("year-stride > 1 exige --allow-provisional; não é estatística final")
    tr_lo, tr_hi, _, _ = cfg.split.folds[args.fold]
    years = list(range(tr_lo, tr_hi + 1))
    print(f"dobra {args.fold}: treino {tr_lo}-{tr_hi} ({len(years)} anos), "
          f"passo {args.year_stride}")

    norm = build_normalizer(cfg, years, year_stride=args.year_stride)
    norm.validate_contract(cfg, years, allow_provisional=args.allow_provisional)
    out = Path(args.out) if args.out else cfg.paths.stats_file.with_name(
        f"norm_stats_fold{args.fold}.npz")
    norm.save(out)
    print(f"gravado {out}")
    print(f"STATS_ID {norm.stats_id}")
    if args.year_stride != 1:
        print("AVISO: year_stride != 1 — estatística de rascunho, não use no treino final.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
