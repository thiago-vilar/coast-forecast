#!/usr/bin/env python3
"""Constrói LANDMASK_ID, REGIONAL_ID, RMR_ID e ocean_input_mask."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import configured_lsm_file, get_config
from oceanatmo.masks import (build_evaluation_masks, build_land_fraction,
                             build_ocean_input_mask, freeze_evaluation_masks)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-mode", choices=["local", "cluster"], default=None)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--lsm", default=None, help=".npy do lsm oficial fracionário [241,481]")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.lsm:
        os.environ["OAF_LSM_FILE"] = str(Path(args.lsm).resolve())
    cfg = get_config(args.env_mode, args.data_root)
    from oceanatmo.invariants import verify_configured_invariants
    if (cfg.paths.artifacts_root / "invariants" / "manifest.json").exists():
        verify_configured_invariants(cfg)
    lsm = configured_lsm_file(cfg.paths)
    build_land_fraction(cfg.paths.data_root, cfg.paths.artifacts_root, lsm, args.force)
    build_ocean_input_mask(cfg.paths.data_root, cfg.paths.artifacts_root, args.force)
    masks = build_evaluation_masks(cfg)
    print(freeze_evaluation_masks(cfg, masks, args.force))
    print(json.dumps(masks.ids, indent=2, ensure_ascii=False))
    if masks.ids["landmask_provisional"]:
        raise RuntimeError("máscara provisória não pode sair deste fluxo")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
