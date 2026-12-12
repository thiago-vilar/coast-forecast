"""Máscaras espaciais e pesos de avaliação.

Quatro máscaras distintas, que **não podem ser a mesma coisa**:

``ocean_input_mask``
    célula com estado oceânico válido no ORAS5. Governa as convoluções
    mascaradas do encoder oceânico. É a validade das *entradas*.

``target_land_fraction``
    fração de terra em ``[0,1]``. Governa o componente terrestre da loss e as
    métricas ponderadas. É a definição do *alvo* — e vem do ERA5, porque ``tp``
    é um campo do ERA5 e é ele que decide onde chove.

``regional_eval_mask`` / ``rmr_eval_weights``
    recortes congelados de avaliação.

A fonte da fração de terra é obrigatoriamente o campo invariante ``lsm`` do
ERA5. O proxy histórico de NaN do SST só pode ser solicitado explicitamente
para diagnóstico, nunca pelo fluxo normal de máscaras/treino/cluster.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .zarr_reader import StorePool
from .invariants import file_sha256, read_rmr_geometry, validate_field, verify_configured_invariants

LAND_ALGORITHM_VERSION = 3
OCEAN_MASK_ALGORITHM_VERSION = 2
RMR_ALGORITHM_VERSION = 2


# --------------------------------------------------------------------------- utilitários
def sha256_array(a: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(str(a.shape).encode())
    h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def _atomic_save_npz(path: Path, **arrays) -> None:
    """Gravação atômica de .npz.

    ``np.savez`` acrescenta ``.npz`` a qualquer nome que não termine nele, então
    o temporário precisa já terminar em ``.npz`` — caso contrário o arquivo
    escrito é ``x.npz.tmp.npz`` e o ``replace`` falha com FileNotFoundError.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


# --------------------------------------------------------------------------- construção
def build_land_fraction(data_root: Path, artifacts_root: Path,
                        lsm_file: Path | None = None,
                        force: bool = False,
                        allow_provisional: bool = False) -> tuple[np.ndarray, dict]:
    """Devolve ``land_fraction`` em [0,1] no grid completo e o manifesto.

    ``lsm_file`` é um ``.npy`` com o campo invariante do ERA5. Sem ele, o
    caminho normal falha claramente; o proxy antigo só existe com opt-in.
    """
    out = artifacts_root / "masks" / "land_fraction.npz"
    if out.exists() and not force:
        z = np.load(out, allow_pickle=False)
        manifest = json.loads(str(z["manifest"]))
        cached = z["land_fraction"].copy()
        z.close()  # Windows impede substituir NPZ ainda aberto
        validate_field(cached, "lsm")
        if sha256_array(cached) != manifest.get("sha256"):
            raise ValueError("checksum da máscara de terra diverge; regenere explicitamente")
        source_kind = manifest.get("source", {}).get("kind")
        wants_official = lsm_file is not None
        if (manifest.get("algorithm_version") == LAND_ALGORITHM_VERSION
                and (not wants_official or (source_kind == "era5_lsm_official"
                     and manifest["source"].get("input_sha256") == file_sha256(Path(lsm_file))))
                and (not manifest.get("provisional", True) or allow_provisional)):
            return cached, manifest

    if lsm_file is not None and Path(lsm_file).exists():
        land = np.load(lsm_file).astype(np.float32)
        validate_field(land, "lsm")
        source = {"kind": "era5_lsm_official", "file_name": Path(lsm_file).name,
                  "input_sha256": hashlib.sha256(Path(lsm_file).read_bytes()).hexdigest(),
                  "note": "fração contínua de terra"}
    elif allow_provisional:
        pool = StorePool(data_root, "ERA5", max_open=1, cache_bytes=200_000_000)
        years = pool.available_years()
        if not years:
            raise FileNotFoundError(f"nenhum store ERA5 em {data_root}")
        stable_land = None
        sample_hashes: dict[str, str] = {}
        for year in years:                       # NaN em TODOS os anos => terra
            store = pool(year)
            first = store.read("sst", (slice(0, 1), slice(None), slice(None)))[0]
            nan = np.isnan(first)
            sample_hashes[str(year)] = sha256_array(nan)
            stable_land = nan if stable_land is None else (stable_land & nan)
            store.clear_cache()
        land = stable_land.astype(np.float32)
        source = {
            "kind": "proxy_sst_nan_intersection",
            "years": years,
            "sample_hashes": sample_hashes,
            "inputs_sha256": hashlib.sha256(
                json.dumps(sample_hashes, sort_keys=True).encode()).hexdigest(),
            "note": "PROVISÓRIO — NaN no primeiro dia de cada ano; substituir pelo lsm oficial",
        }
    else:
        raise FileNotFoundError(
            "LSM ERA5 oficial ausente. Coloque o campo em "
            "artifacts/masks/era5_lsm.npy ou defina OAF_LSM_FILE; "
            "o proxy SST está desativado no fluxo de produção."
        )

    manifest = {
        "artifact": "land_fraction",
        "algorithm_version": LAND_ALGORITHM_VERSION,
        "shape": list(land.shape),
        "source": source,
        "sha256": sha256_array(land),
        "land_cells_ge_half": int((land >= 0.5).sum()),
        "provisional": source["kind"] != "era5_lsm_official",
    }
    _atomic_save_npz(out, land_fraction=land, manifest=np.array(json.dumps(manifest)))
    return land, manifest


def landmask_id(manifest: dict) -> str:
    source = manifest.get("source", {})
    identity = {
        "algorithm_version": manifest.get("algorithm_version"),
        "shape": manifest.get("shape"),
        "output_sha256": manifest.get("sha256"),
        "source_kind": source.get("kind"),
        "source_input_sha256": source.get("input_sha256", source.get("inputs_sha256")),
        "source_years": source.get("years"),
    }
    payload = json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()
    return "landmask:" + hashlib.sha256(payload).hexdigest()


def build_ocean_input_mask(data_root: Path, artifacts_root: Path,
                           force: bool = False) -> np.ndarray:
    """Proxy estático: todas variáveis finitas no PRIMEIRO mês de cada ano.

    O loader aplica também validade dinâmica de cada mês realmente consumido.
    """
    out = artifacts_root / "masks" / "ocean_input_mask.npz"
    if out.exists() and not force:
        z = np.load(out, allow_pickle=False)
        if "manifest" in z.files:
            manifest = json.loads(str(z["manifest"]))
            cached = z["mask"].copy()
            z.close()
            if manifest.get("algorithm_version") == OCEAN_MASK_ALGORITHM_VERSION:
                if cached.shape != (241, 481) or sha256_array(cached) != manifest.get("sha256"):
                    raise ValueError("máscara oceânica adulterada ou shape incorreto")
                return cached
        else:
            z.close()
    from config import OCEAN_CHANNELS
    pool = StorePool(data_root, "ORAS5", max_open=1, cache_bytes=100_000_000)
    years = pool.available_years()
    if not years:
        raise FileNotFoundError(f"nenhum store ORAS5 em {data_root}")
    mask = None
    sample_hashes: dict[str, str] = {}
    for year in years:
        store = pool(year)
        year_valid = None
        for name in OCEAN_CHANNELS:
            field = store.read(name, (slice(0, 1), slice(None), slice(None)))[0]
            finite = np.isfinite(field)
            year_valid = finite if year_valid is None else (year_valid & finite)
        sample_hashes[str(year)] = sha256_array(year_valid)
        mask = year_valid if mask is None else (mask & year_valid)
        store.clear_cache()
    manifest = {
        "artifact": "ocean_input_mask",
        "algorithm_version": OCEAN_MASK_ALGORITHM_VERSION,
        "rule": "todas as 5 variáveis finitas no primeiro passo de todos os anos",
        "years": years,
        "sample_hashes": sample_hashes,
        "inputs_sha256": hashlib.sha256(
            json.dumps(sample_hashes, sort_keys=True).encode()).hexdigest(),
        "sha256": sha256_array(mask),
    }
    _atomic_save_npz(out, mask=mask, manifest=np.array(json.dumps(manifest)))
    return mask


# --------------------------------------------------------------------------- recortes
@dataclass(frozen=True)
class EvaluationMasks:
    """Tudo o que o loader devolve como máscara/peso, já recortado ao alvo."""
    land_fraction: np.ndarray        # [Ht, Wt] float32 em [0,1]
    regional: np.ndarray             # [Ht, Wt] bool — domínio de avaliação regional
    area_weight: np.ndarray          # [Ht, 1] cos(latitude)
    rmr_weights: np.ndarray          # [Ht, Wt] float32, soma 1 sobre a RMR
    ocean_input: np.ndarray          # [Hc, Wc] bool — no recorte de CONTEXTO
    context_land_fraction: np.ndarray # [Hc, Wc] float32 — invariante de entrada
    ids: dict

    @property
    def regional_weights(self) -> np.ndarray:
        """Peso regional = fração de terra × cos(lat), normalizado."""
        w = self.land_fraction * self.regional * self.area_weight
        s = w.sum()
        return (w / s).astype(np.float32) if s > 0 else w.astype(np.float32)


def cos_latitude(lat_index_start: int, n_lat: int) -> np.ndarray:
    from config import LAT0, DLAT
    lats = LAT0 + (np.arange(n_lat) + lat_index_start) * DLAT
    return np.cos(np.deg2rad(lats)).astype(np.float32)


def build_evaluation_masks(cfg, rmr_bbox: tuple[float, float, float, float] | None = None) -> EvaluationMasks:
    """Monta as máscaras recortadas para o domínio-alvo e o de contexto.

    ``rmr_bbox`` vem do ``DomainConfig`` e só é fallback explícito. Com o
    GeoJSON oficial, cada célula é subamostrada em 8×8 pontos e o peso usa a
    fração de área coberta pelo polígono, multiplicada por LSM e cos(latitude).
    """
    from config import LAT0, LON0, DLAT, DLON, configured_lsm_file

    registration = cfg.paths.artifacts_root / "invariants" / "manifest.json"
    if registration.exists():
        verify_configured_invariants(cfg)
    lsm_candidate = configured_lsm_file(cfg.paths)
    land_full, land_manifest = build_land_fraction(
        cfg.paths.data_root, cfg.paths.artifacts_root,
        lsm_file=lsm_candidate)
    ocean_full = build_ocean_input_mask(cfg.paths.data_root, cfg.paths.artifacts_root)

    ta, tb, tc, td = cfg.domain.target_index()
    ca, cb, cc, cd = cfg.domain.context_index()
    land = land_full[ta:tb + 1, tc:td + 1].astype(np.float32)
    land_ctx = land_full[ca:cb + 1, cc:cd + 1].astype(np.float32)
    ocean_ctx = ocean_full[ca:cb + 1, cc:cd + 1]

    regional = land > 0.0                      # avaliação regional: onde há terra
    area_weight = cos_latitude(ta, land.shape[0])[:, None]

    rmr_bbox = tuple(rmr_bbox or cfg.domain.rmr_bbox)
    n, s, w, e = rmr_bbox
    rmr = np.zeros_like(land, dtype=np.float32)
    coslat = area_weight[:, 0]
    geometry_file = cfg.paths.artifacts_root / "invariants" / "rmr.geojson"
    geometry_id = "bbox:provisional"
    rmr_rule = "subamostragem 8x8 na envoltoria; lsm*cos(lat)"

    def fraction_8x8(predicate, cx: float, cy: float) -> float:
        offsets = (np.arange(8, dtype=np.float64) + 0.5) / 8.0 - 0.5
        inside = 0
        for oy in offsets:
            for ox in offsets:
                inside += int(predicate(cx + ox * DLON, cy + oy * abs(DLAT)))
        return inside / 64.0

    if geometry_file.exists():
        from shapely.geometry import Point
        geometry = read_rmr_geometry(geometry_file)
        geometry_id = "geojson:" + file_sha256(geometry_file)
        rmr_rule = "fracao por subamostragem 8x8 do GeoJSON EPSG4326 * lsm * cos(lat)"
        predicate = lambda x, y: geometry.covers(Point(x, y))
    else:
        predicate = lambda x, y: (w <= x <= e and s <= y <= n)

    for i in range(land.shape[0]):
        cy = LAT0 + (ta + i) * DLAT
        for j in range(land.shape[1]):
            cx = LON0 + (tc + j) * DLON
            fraction = fraction_8x8(predicate, cx, cy)
            if fraction:
                rmr[i, j] = fraction * land[i, j] * coslat[i]
    total = rmr.sum()
    if total > 0:
        rmr /= total

    inventory_file = cfg.paths.artifacts_root / "inventory" / "inventory.json"
    inventory = (json.loads(inventory_file.read_text(encoding="utf-8"))
                 if inventory_file.exists() else {})
    from config import configured_orography_file
    orography_file = configured_orography_file(cfg.paths)
    if orography_file.exists():
        orography = np.load(orography_file)
        validate_field(orography, "orography")
        orography_id = "orography:" + sha256_array(orography)
    else:
        orography_id = "orography:missing"
    ids = {
        "INVENTORY_ID": inventory.get("INVENTORY_ID", "inventory:missing"),
        "inventory_inspection": inventory.get("inspection", "missing"),
        "LANDMASK_ID": landmask_id(land_manifest),
        "landmask_provisional": land_manifest["provisional"],
        "rmr_provisional": not geometry_file.exists(),
        "REGIONAL_ID": "regional:" + hashlib.sha256(
            json.dumps({"bbox": list(cfg.domain.target_bbox),
                        "shape": list(land.shape),
                        "land_sha": sha256_array(land),
                        "weights_sha": sha256_array(
                            land * regional * area_weight),
                        "rule": "land_fraction * cos(latitude)"},
                       sort_keys=True).encode()).hexdigest(),
        "RMR_ID": "rmr:" + hashlib.sha256(
            json.dumps({"geometry_id": geometry_id, "bbox_fallback": list(rmr_bbox),
                        "weights_sha": sha256_array(rmr), "rule": rmr_rule,
                        "algorithm_version": RMR_ALGORITHM_VERSION,
                        "provisional": not geometry_file.exists()}, sort_keys=True).encode()).hexdigest(),
        "OCEANMASK_ID": "oceanmask:" + sha256_array(ocean_full),
        "OROGRAPHY_ID": orography_id,
    }
    registration = cfg.paths.artifacts_root / "invariants" / "manifest.json"
    ids["invariants_verified"] = False
    if registration.exists():
        ids["invariants_verified"] = True
    ids["INVARIANTS_ID"] = "invariants:" + (file_sha256(registration) if registration.exists() else "missing")
    return EvaluationMasks(land_fraction=land, regional=regional,
                           area_weight=area_weight, rmr_weights=rmr,
                           ocean_input=ocean_ctx, context_land_fraction=land_ctx,
                           ids=ids)


def freeze_evaluation_masks(cfg, masks: EvaluationMasks, force: bool = False) -> Path:
    """Congela domínio e pesos em arquivo verificável, sem paths da máquina de origem."""
    path = cfg.paths.artifacts_root / "masks" / "evaluation.npz"
    fields = {"land_fraction": masks.land_fraction, "regional": masks.regional,
              "regional_weights": masks.regional_weights, "rmr_weights": masks.rmr_weights,
              "ocean_input": masks.ocean_input, "context_land_fraction": masks.context_land_fraction}
    manifest = {"schema_version": 1, "ids": masks.ids,
                "target_bbox": list(cfg.domain.target_bbox),
                "context_bbox": list(cfg.domain.context_bbox),
                "rmr_bbox": list(cfg.domain.rmr_bbox),
                "target_indices": list(cfg.domain.target_index()),
                "shape": list(cfg.domain.target_shape()),
                "arrays": {k: sha256_array(v) for k, v in fields.items()},
                "rmr_algorithm_version": RMR_ALGORITHM_VERSION,
                "rmr_weighting_caveat": "lsm * fracao administrativa por subamostragem 8x8 * cos(latitude)"}
    if path.exists() and not force:
        verify_frozen_masks(cfg, masks)
        return path
    _atomic_save_npz(path, **fields, manifest=np.array(json.dumps(manifest, sort_keys=True)))
    return path


def verify_frozen_masks(cfg, masks: EvaluationMasks) -> None:
    path = cfg.paths.artifacts_root / "masks" / "evaluation.npz"
    current = {"land_fraction": masks.land_fraction, "regional": masks.regional,
               "regional_weights": masks.regional_weights, "rmr_weights": masks.rmr_weights,
               "ocean_input": masks.ocean_input, "context_land_fraction": masks.context_land_fraction}
    with np.load(path, allow_pickle=False) as data:
        manifest = json.loads(str(data["manifest"]))
        if manifest.get("schema_version") != 1 or set(manifest["arrays"]) != set(current):
            raise ValueError("campos/schema do domínio congelado incompatíveis")
        if (manifest["ids"] != masks.ids or manifest["target_bbox"] != list(cfg.domain.target_bbox)
                or manifest["context_bbox"] != list(cfg.domain.context_bbox)
                or manifest.get("rmr_bbox") != list(cfg.domain.rmr_bbox)
                or manifest.get("rmr_algorithm_version") != RMR_ALGORITHM_VERSION):
            raise ValueError("domínio/IDs divergentes do congelado; versione/reconstrua máscaras antes do treino")
        for name, expected in manifest["arrays"].items():
            if sha256_array(data[name]) != expected:
                raise ValueError(f"peso/máscara congelado adulterado: {name}")
            if sha256_array(current[name]) != expected:
                raise ValueError(f"peso/máscara congelado diverge dos invariantes atuais: {name}")
