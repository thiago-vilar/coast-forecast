#!/usr/bin/env python3
"""Avaliação regional/RMR e baselines pareados; não treina nem calibra no teste."""
from __future__ import annotations
import argparse
from pathlib import Path
import torch
from config import (ATMO_CHANNELS, OCEAN_CHANNELS, EXCEEDANCE_THRESHOLDS_MM,
                    LEGACY_EXCEEDANCE_THRESHOLDS_MM, RAIN_DISTRIBUTION_CONTRACT,
                    get_config, restore_checkpoint_config)
from oceanatmo.baselines import ClimatologyForecast
from oceanatmo.checkpoint import CheckpointManager, ExponentialMovingAverage, read_verified_checkpoint
from oceanatmo.data_loader import build_dataloader
from oceanatmo.losses import RainDistribution
from oceanatmo.masks import build_evaluation_masks, verify_frozen_masks
from oceanatmo.metrics import MetricAccumulator, ProbabilityCutoffScanner
from oceanatmo.model import build_model
from oceanatmo.normalization import load_matching_normalizer
from oceanatmo.reporting import print_technical_panel, print_metrics_panel, section, rows, write_report
from oceanatmo.verification import (PersistenceDistribution, ClimatologyDistribution,
                                    skill_comparison, cutoff_calibration_years)
from oceanatmo.runtime import amp_context, validate_static_channels


@torch.no_grad()
def calibrate_cutoffs(model, loader, cfg, device, climatology, thresholds):
    """Varre p* em 2020–2021, sem tocar no período avaliado."""
    names = ["model", "persistence"] + (["climatology"] if climatology else [])
    scanners = {name: ProbabilityCutoffScanner() for name in names}
    model.eval()
    for batch in loader:
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        with amp_context(cfg, device):
            raw = model(batch)
        forecasts = {
            "model": RainDistribution(raw.float(), cfg.model.mixture_components,
                                      cfg.model.mixture_family),
            "persistence": PersistenceDistribution(batch["persistence_mm"],
                                                    len(cfg.data.lead_days)),
        }
        valid = batch["target_valid"].bool() & batch["persistence_valid"][:, None].bool()
        if climatology:
            forecasts["climatology"] = ClimatologyDistribution(
                climatology, batch["issue_date"], cfg.data.lead_days, device)
            valid = valid & forecasts["climatology"].valid[:, :, 0].bool()
        for name, forecast in forecasts.items():
            for tau in thresholds:
                scanners[name].update(forecast.exceedance(tau),
                                      batch["y_rain_mm"] >= tau,
                                      batch["regional_weights"], valid)
    return {name: scanner.best() for name, scanner in scanners.items()}


@torch.no_grad()
def evaluate(model, loader, cfg, device, climatology=None, n_samples=64, legacy_25=False,
             cutoffs=None):
    model.eval()
    thresholds = tuple(sorted(set(EXCEEDANCE_THRESHOLDS_MM +
                         (LEGACY_EXCEEDANCE_THRESHOLDS_MM if legacy_25 else ()))))
    names = ["model", "persistence"] + (["climatology"] if climatology else [])
    cutoffs = cutoffs or {}
    accumulators = {domain: {name: MetricAccumulator(
                                tuple(cfg.data.lead_days), thresholds,
                                decision_threshold=float(cutoffs.get(name, 0.5)))
                            for name in names} for domain in ("regional", "rmr")}
    dates = []
    for batch in loader:
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        dates.extend(batch["issue_date"])
        with amp_context(cfg, device):
            raw = model(batch)
        forecasts = {
            "model": RainDistribution(raw.float(), cfg.model.mixture_components, cfg.model.mixture_family),
            "persistence": PersistenceDistribution(batch["persistence_mm"], len(cfg.data.lead_days))}
        valid = batch["target_valid"].bool() & batch["persistence_valid"][:, None].bool()
        if climatology:
            forecasts["climatology"] = ClimatologyDistribution(climatology, batch["issue_date"],
                                                               cfg.data.lead_days, device)
            valid = valid & forecasts["climatology"].valid[:, :, 0].bool()
        for domain, weight_key in (("regional", "regional_weights"), ("rmr", "rmr_weights")):
            for name, forecast in forecasts.items():
                accumulators[domain][name].update(forecast, batch["y_rain_mm"], batch[weight_key],
                    n_samples=0 if name == "climatology" else (1 if name == "persistence" else n_samples),
                    valid=valid, issue_dates=batch["issue_date"])
    if not dates:
        raise ValueError("nenhuma emissão avaliável; revise anos/embargo")
    report = {domain: {name: acc.summary() for name, acc in group.items()}
              for domain, group in accumulators.items()}
    for domain in accumulators:
        report[domain]["skill"] = {name: skill_comparison(report[domain]["model"], report[domain][name])
                                    for name in names if name != "model"}
    report["catalog"] = {"issue_count": len(dates), "first": min(dates), "last": max(dates),
                         "issue_dates": dates, "embargo_days": cfg.split.embargo_days,
                         "comparison_support": "intersection: observed target, persistence and climatology validity"}
    report["climatology_crps"] = "not_estimated: frequencies and mean only, no continuous sampler"
    report["probability_cutoffs"] = {k: float(v) for k, v in cutoffs.items()}
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--env-mode", choices=["local", "cluster"])
    ap.add_argument("--data-root")
    ap.add_argument("--runs-root")
    ap.add_argument("--years", nargs=2, type=int, required=True)
    ap.add_argument("--stats")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--use-raw-weights", action="store_true")
    ap.add_argument("--i-am-opening-the-blind-test", action="store_true")
    ap.add_argument("--skip-climatology", action="store_true", help="diagnóstico: somente persistência")
    ap.add_argument("--legacy-25", action="store_true", help="inclui >=25 mm, sem mudar as seis classes")
    ap.add_argument("--n-samples", type=int, default=64)
    ap.add_argument("--skip-cutoff-scan", action="store_true",
                    help="diagnóstico: mantém p*=0.5 sem varrer a calibração")
    ap.add_argument("--in-sample", action="store_true",
                    help="diagnóstico no treino; exige --skip-climatology --skip-cutoff-scan")
    args = ap.parse_args(argv)
    if args.n_samples < 2:
        ap.error("use ao menos duas amostras para CRPS neural")
    if args.in_sample and not (args.skip_climatology and args.skip_cutoff_scan):
        ap.error("--in-sample exige --skip-climatology e --skip-cutoff-scan")
    header = read_verified_checkpoint(args.checkpoint)
    cfg = restore_checkpoint_config(get_config(args.env_mode, args.data_root, args.runs_root), header.get("config"))
    lo, hi = args.years
    if lo > hi:
        ap.error("anos de avaliação invertidos")
    blind_lo, blind_hi = cfg.split.blind_test_years
    blind = not (hi < blind_lo or lo > blind_hi)
    if blind and not args.i_am_opening_the_blind_test:
        ap.error("teste cego exige protocolo congelado e --i-am-opening-the-blind-test")
    fold = header["config"]["fold"]
    tr_lo, tr_hi, _, _ = cfg.split.folds[fold]
    train_years = list(range(tr_lo, tr_hi + 1))
    eval_years = list(range(lo, hi + 1))
    if set(train_years) & set(eval_years) and not args.in_sample:
        raise ValueError("anos de treino e avaliação se sobrepõem; revisão temporal obrigatória")
    calibration_years = cutoff_calibration_years(cfg, train_years, eval_years,
                                                 args.skip_cutoff_scan)
    out = args.out or cfg.paths.logs / f"eval_{lo}_{hi}.json"
    if out.exists():
        raise FileExistsError(f"relatório já existe; escolha --out novo: {out}")
    masks = build_evaluation_masks(cfg)
    if (cfg.paths.artifacts_root / "masks" / "evaluation.npz").exists():
        verify_frozen_masks(cfg, masks)
    _, normalizer = load_matching_normalizer(Path(args.stats) if args.stats else cfg.paths.stats_file,
                                              header.get("data_ids", {}).get("STATS_ID"))
    normalizer.validate_contract(cfg, train_years, allow_provisional=True)
    loader, dataset, _ = build_dataloader(cfg, eval_years, normalizer, masks,
                                          train=False, embargo_days=cfg.split.embargo_days)
    validate_static_channels(header["config"], dataset.static_channel_names, dataset.static.shape[0])
    device = cfg.resolved_device()
    model = build_model(cfg, len(ATMO_CHANNELS), len(OCEAN_CHANNELS), dataset.static.shape[0],
                         cfg.domain.target_slice_within_context()).to(device)
    ema = ExponentialMovingAverage(model, cfg.train.ema_decay)
    ids = {**masks.ids, "STATS_ID": normalizer.stats_id, "LABEL_CONTRACT_ID": RAIN_DISTRIBUTION_CONTRACT}
    CheckpointManager(args.checkpoint.parent, data_ids=ids).load(args.checkpoint, model=model, ema=ema)
    if not args.use_raw_weights:
        ema.copy_to(model)
    climatology = None
    if not args.skip_climatology:
        print(f"[baseline] climatologia somente de {tr_lo} a {tr_hi}; nenhum ajuste no teste", flush=True)
        taus = tuple(sorted(set(EXCEEDANCE_THRESHOLDS_MM + LEGACY_EXCEEDANCE_THRESHOLDS_MM)))
        climatology = ClimatologyForecast(taus).fit(dataset.axis, train_years, (dataset.tgt_y, dataset.tgt_x))
        climatology.validate_evaluation_years(eval_years)
    cutoffs = {"model": 0.5, "persistence": 0.5}
    if climatology:
        cutoffs["climatology"] = 0.5
    if calibration_years:
        calibration_loader, _, _ = build_dataloader(
            cfg, calibration_years, normalizer, masks,
            train=False, embargo_days=cfg.split.embargo_days)
        cutoff_thresholds = tuple(sorted(set(EXCEEDANCE_THRESHOLDS_MM +
            (LEGACY_EXCEEDANCE_THRESHOLDS_MM if args.legacy_25 else ()))))
        cutoffs = calibrate_cutoffs(model, calibration_loader, cfg, device,
                                    climatology, cutoff_thresholds)
        print(f"[p*] calibração separada {calibration_years[0]}-{calibration_years[-1]}: {cutoffs}", flush=True)
    else:
        print("[p*] corte fixo 0.5; nenhum ajuste com rótulos de anos futuros/avaliados", flush=True)
    report = evaluate(model, loader, cfg, device, climatology, args.n_samples,
                      args.legacy_25, cutoffs)
    report.update(years=[lo, hi], checkpoint=str(args.checkpoint), data_ids=ids,
                  weights="raw" if args.use_raw_weights else "ema", blind_test=blind,
                  training_years=[tr_lo, tr_hi],
                  in_sample_diagnostic=args.in_sample,
                  cutoff_calibration={"years": calibration_years,
                    "method": "pooled_regional_weighted_CSI" if calibration_years else "fixed_0.5"},
                  provisional_artifacts=not masks.ids.get("invariants_verified", False),
                  checkpoint_smoke_limits=header["config"].get("smoke_limits"))
    write_report(out, report)
    print_technical_panel(cfg, model.param_count)
    section("TESTE CEGO EXECUTADO" if blind else "AVALIACAO EXECUTADA | VALIDACAO/CALIBRACAO/HINDCAST")
    rows([("Anos avaliados", f"{lo}-{hi}"), ("Emissoes", report["catalog"]["issue_count"]),
          ("Treino de origem", f"{tr_lo}-{tr_hi}"), ("Pesos", report["weights"]), ("Relatorio", out)])
    for domain in ("regional", "rmr"):
        for name in ("model", "persistence", "climatology"):
            if name in report[domain]:
                print_metrics_panel(report[domain][name], f"{domain.upper()} | {name.upper()}")
        section(f"{domain.upper()} | SKILL PAREADO")
        rows([(name, {k:v for k,v in skill.items() if k != "by_event"})
              for name, skill in report[domain]["skill"].items()])
    print("IC do CSI: bootstrap em blocos de 30 dias; CRPS climatológico contínuo: N/E.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
