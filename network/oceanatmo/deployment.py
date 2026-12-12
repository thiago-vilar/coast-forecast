"""Verificação de artefatos de transferência, sem reconstrução ou leitura de chunks."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath

import numpy as np

from .invariants import file_sha256, read_rmr_geometry, verify_configured_invariants
from .masks import (LAND_ALGORITHM_VERSION, OCEAN_MASK_ALGORITHM_VERSION,
                    build_evaluation_masks, sha256_array, verify_frozen_masks)
from .normalization import Normalizer


def verify_inventory(cfg, check_metadata=False):
    path = cfg.paths.artifacts_root / "inventory" / "inventory.json"
    inventory = json.loads(path.read_text(encoding="utf-8"))
    if (inventory.get("schema_version") != 2
            or inventory.get("inspection") != "metadata_full" or not inventory.get("stores")):
        raise ValueError("inventário completo ausente/incompatível")
    identity = {k: v for k, v in inventory.items()
                if k not in ("INVENTORY_ID", "generated_at_utc", "data_root_runtime")}
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False,
                            separators=(",", ":")).encode()).hexdigest()
    if inventory.get("INVENTORY_ID") != "inventory:" + digest:
        raise ValueError("INVENTORY_ID diverge do conteúdo")
    if check_metadata:
        if not cfg.paths.data_root.is_dir():
            raise FileNotFoundError(f"dados não montados: {cfg.paths.data_root}")
        for record in inventory["stores"]:
            for name, expected in record["metadata_sha256"].items():
                relative = PurePosixPath(record["store"]) / name
                if relative.is_absolute() or ".." in relative.parts or "\\" in str(relative):
                    raise ValueError("caminho inválido no inventário")
                if file_sha256(cfg.paths.data_root / str(relative)) != expected:
                    raise ValueError(f"metadado divergente no destino: {relative}")
    return inventory


def verify_static_bundle(cfg):
    """Valida caches ANTES de reconstruir pesos em memória; nunca cria um proxy."""
    root = cfg.paths.artifacts_root
    registration = verify_configured_invariants(cfg)
    for filename, key, version in (("land_fraction.npz", "land_fraction", LAND_ALGORITHM_VERSION),
                                   ("ocean_input_mask.npz", "mask", OCEAN_MASK_ALGORITHM_VERSION)):
        with np.load(root / "masks" / filename, allow_pickle=False) as data:
            manifest = json.loads(str(data["manifest"]))
            array = data[key]
            if (array.shape != (241, 481) or not np.isfinite(array).all()
                    or manifest.get("algorithm_version") != version
                    or sha256_array(array) != manifest.get("sha256")):
                raise ValueError(f"cache de máscara inválido: {filename}")
            if key == "land_fraction":
                source = manifest.get("source", {})
                if (manifest.get("provisional", True) or source.get("kind") != "era5_lsm_official"
                        or source.get("input_sha256") != registration["files"]["lsm.npy"]["sha256"]):
                    raise ValueError("cache LSM provisório ou incompatível com o registro")
                if not np.array_equal(array, np.load(root / "invariants" / "lsm.npy", allow_pickle=False)):
                    raise ValueError("fração terrestre diverge do LSM registrado")
            elif array.dtype != np.dtype(bool) or not array.any():
                raise ValueError("máscara de entrada oceânica deve ser booleana e não vazia")
    masks = build_evaluation_masks(cfg)
    verify_frozen_masks(cfg, masks)
    if (masks.ids["landmask_provisional"] or masks.ids["rmr_provisional"]
            or not masks.ids["invariants_verified"]):
        raise ValueError("invariantes/máscaras ainda provisórios")
    for name, weights in (("RMR", masks.rmr_weights), ("regional", masks.regional_weights)):
        if (not np.isfinite(weights).all() or (weights < 0).any()
                or not np.isclose(weights.sum(), 1.0, rtol=0, atol=1e-6)):
            raise ValueError(f"pesos {name} inválidos ou sem interseção no alvo")
    lsm = np.load(root / "invariants" / "lsm.npy", allow_pickle=False)
    oro = np.load(root / "invariants" / "orography.npy", allow_pickle=False)
    geometry = read_rmr_geometry(root / "invariants" / "rmr.geojson")
    return {"ids": masks.ids, "grid_shape": list(lsm.shape),
            "lsm_range": [float(lsm.min()), float(lsm.max())],
            "orography_range_m": [float(oro.min()), float(oro.max())],
            "rmr_geometry_type": geometry.geom_type, "rmr_bounds": list(geometry.bounds),
            "rmr_weight_sum": float(masks.rmr_weights.sum()),
            "rmr_nonzero_cells": int(np.count_nonzero(masks.rmr_weights))}


def verify_bundle(cfg, fold=8, *, require_stats=False, check_metadata=False):
    if not 0 <= fold < len(cfg.split.folds):
        raise ValueError("fold inválido")
    inventory = verify_inventory(cfg, check_metadata)
    result = verify_static_bundle(cfg)
    result["inventory_id"] = inventory["INVENTORY_ID"]
    result["metadata_checked"] = check_metadata
    path = cfg.paths.stats_file.with_name(f"norm_stats_fold{fold}.npz")
    result.update(fold=fold, stats_pending=not path.is_file(), stats_id=None)
    if path.is_file():
        normalizer = Normalizer.load(path)
        lo, hi, _, _ = cfg.split.folds[fold]
        normalizer.validate_contract(cfg, list(range(lo, hi + 1)))
        result["stats_id"] = normalizer.stats_id
    elif require_stats:
        raise FileNotFoundError(f"normalização final ausente: {path.name}; execute scripts/build_stats.py --fold {fold}")
    result["next_step"] = ("generate_stats_on_cluster_then_train" if result["stats_pending"]
                           else "train_on_cluster")
    return result
