#!/usr/bin/env python3
"""Mostra configuração sem treinar; resultados não medidos aparecem como N/E."""
import argparse
import contextlib
import io
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import get_config, ATMO_CHANNELS, OCEAN_CHANNELS
from oceanatmo.model import build_model
from oceanatmo.reporting import print_technical_panel


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    cfg = get_config(require_data=False)
    model = build_model(cfg, len(ATMO_CHANNELS), len(OCEAN_CHANNELS), 8,
                         cfg.domain.target_slice_within_context())
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        print("CONFIGURACAO DE PARTIDA - NENHUM TREINO, VALIDACAO OU TESTE EXECUTADO NESTA PREVIA")
        print_technical_panel(cfg, model.param_count)
    print(buffer.getvalue())
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(buffer.getvalue(), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
