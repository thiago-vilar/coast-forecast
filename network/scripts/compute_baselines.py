#!/usr/bin/env python3
"""Baselines sem rede, pareados ao catálogo de treino/avaliação vigente."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import get_config, EXCEEDANCE_THRESHOLDS_MM, LEGACY_EXCEEDANCE_THRESHOLDS_MM
from oceanatmo.zarr_reader import StorePool
from oceanatmo.data_loader import DayAxis, build_catalog
from oceanatmo.masks import build_evaluation_masks
from oceanatmo.baselines import ClimatologyForecast
from oceanatmo.metrics import MetricAccumulator, ProbabilityCutoffScanner
from oceanatmo.verification import (PersistenceDistribution, ClimatologyDistribution,
                                    cutoff_calibration_years)
from oceanatmo.reporting import write_report, print_metrics_panel


def calibrate_baseline_cutoffs(axis, cfg, masks, climatology, thresholds, years):
    """Seleciona p* na janela de calibração, nunca no período reportado."""
    calibration_catalog = build_catalog(axis, list(years), cfg, cfg.split.embargo_days)
    if not calibration_catalog.issues:
        raise ValueError("catálogo de calibração vazio para p*")
    ta, tb, tc, td = cfg.domain.target_index()
    ys, xs = slice(ta, tb + 1), slice(tc, td + 1)
    start = calibration_catalog.issues[0] - 1
    block = axis.read_range("tp", start,
                            calibration_catalog.issues[-1] + max(cfg.data.lead_days) + 1,
                            ys, xs) * 1000
    names = ["persistence"] + (["climatology"] if climatology else [])
    scanners = {name: ProbabilityCutoffScanner() for name in names}
    regional = torch.from_numpy(masks.regional_weights)
    for i in range(0, len(calibration_catalog), 16):
        issues = calibration_catalog.issues[i:i + 16]
        dates = calibration_catalog.dates[i:i + 16]
        y = torch.from_numpy(np.stack([block[np.array(cfg.data.lead_days) + g - start]
                                       for g in issues]))
        last = torch.from_numpy(np.stack([block[g - 1 - start] for g in issues]))
        valid = torch.isfinite(y) & (y >= 0) & (torch.isfinite(last) & (last >= 0))[:, None]
        pred = {"persistence": PersistenceDistribution(
            torch.nan_to_num(last, nan=0).clamp(min=0), len(cfg.data.lead_days))}
        if climatology:
            pred["climatology"] = ClimatologyDistribution(
                climatology, dates, cfg.data.lead_days, "cpu")
            valid &= pred["climatology"].valid[:, :, 0].bool()
        for name, forecast in pred.items():
            for tau in thresholds:
                scanners[name].update(forecast.exceedance(tau), y >= tau,
                                      regional, valid)
    return {name: scanner.best() for name, scanner in scanners.items()}


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--env-mode",choices=["local","cluster"])
    ap.add_argument("--data-root")
    ap.add_argument("--years",nargs=2,type=int,required=True)
    ap.add_argument("--fold",type=int,default=8)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--skip-climatology",action="store_true")
    ap.add_argument("--i-am-opening-the-blind-test",action="store_true")
    ap.add_argument("--legacy-25",action="store_true")
    ap.add_argument("--skip-cutoff-scan",action="store_true")
    args=ap.parse_args(argv)
    cfg=get_config(args.env_mode,args.data_root)
    if not 0 <= args.fold < len(cfg.split.folds): ap.error("fold invalido")
    lo,hi=args.years
    eval_years = list(range(lo, hi + 1))
    if lo>hi: ap.error("anos invertidos")
    if not (hi<cfg.split.blind_test_years[0] or lo>cfg.split.blind_test_years[1]) and not args.i_am_opening_the_blind_test:
        ap.error("teste cego exige --i-am-opening-the-blind-test")
    if args.out.exists(): raise FileExistsError(args.out)
    tr_lo,tr_hi,_,_=cfg.split.folds[args.fold]
    train_years = list(range(tr_lo, tr_hi + 1))
    if set(train_years) & set(eval_years):
        raise ValueError("anos de treino e avaliação se sobrepõem")
    calibration_years = cutoff_calibration_years(cfg, train_years, eval_years,
                                                 args.skip_cutoff_scan)
    masks=build_evaluation_masks(cfg)
    pool=StorePool(cfg.paths.data_root,"ERA5",max_open=2,cache_bytes=cfg.data.cache_bytes)
    axis=DayAxis(pool,cfg.data.first_year,cfg.data.last_year)
    catalog=build_catalog(axis,list(range(lo,hi+1)),cfg,cfg.split.embargo_days)
    if not catalog.issues: raise ValueError("catalogo vazio")
    ta,tb,tc,td=cfg.domain.target_index()
    ys,xs=slice(ta,tb+1),slice(tc,td+1)
    thresholds=tuple(sorted(set(EXCEEDANCE_THRESHOLDS_MM + (LEGACY_EXCEEDANCE_THRESHOLDS_MM if args.legacy_25 else ()))))
    climatology=None
    if not args.skip_climatology:
        climatology=ClimatologyForecast(thresholds).fit(axis,train_years,(ys,xs))
        climatology.validate_evaluation_years(eval_years)
    names=["persistence"]+(["climatology"] if climatology else [])
    cutoffs = {name: 0.5 for name in names}
    if calibration_years:
        cutoffs = calibrate_baseline_cutoffs(
            axis, cfg, masks, climatology, thresholds, calibration_years)
    print(f"[p*] anos de calibração={calibration_years or 'nenhum; corte fixo'}: {cutoffs}", flush=True)
    accumulators={domain:{name:MetricAccumulator(tuple(cfg.data.lead_days),thresholds,
                                                   decision_threshold=cutoffs.get(name, 0.5))
                           for name in names}
                  for domain in ("regional","rmr")}
    start=catalog.issues[0]-1
    block=axis.read_range("tp",start,catalog.issues[-1]+max(cfg.data.lead_days)+1,ys,xs)*1000
    for i in range(0,len(catalog),16):
        issues=catalog.issues[i:i+16]
        dates=catalog.dates[i:i+16]
        y=torch.from_numpy(np.stack([block[np.array(cfg.data.lead_days)+g-start] for g in issues]))
        last=torch.from_numpy(np.stack([block[g-1-start] for g in issues]))
        valid=torch.isfinite(y)&(y>=0)&(torch.isfinite(last)&(last>=0))[:,None]
        pred={"persistence":PersistenceDistribution(torch.nan_to_num(last,nan=0).clamp(min=0),len(cfg.data.lead_days))}
        if climatology:
            pred["climatology"]=ClimatologyDistribution(climatology,dates,cfg.data.lead_days,"cpu")
            valid &= pred["climatology"].valid[:,:,0].bool()
        for domain,weights in (("regional",masks.regional_weights),("rmr",masks.rmr_weights)):
            for name,forecast in pred.items():
                accumulators[domain][name].update(
                    forecast, y, torch.from_numpy(weights),
                    n_samples=0 if name == "climatology" else 1,
                    valid=valid, issue_dates=dates)
    report={domain:{name:acc.summary() for name,acc in group.items()} for domain,group in accumulators.items()}
    report.update(years=[lo,hi],train_years=[tr_lo,tr_hi],data_ids=masks.ids,
                  probability_cutoffs=cutoffs,
                  cutoff_calibration={"years":calibration_years,
                    "method":"pooled_regional_weighted_CSI" if calibration_years else "fixed_0.5"},
                  catalog={"issue_dates":catalog.dates,"embargo_days":cfg.split.embargo_days,
                           "n_issues":len(catalog)},weighting="land_fraction*cos(latitude)")
    write_report(args.out,report)
    for domain in accumulators:
        for name in names: print_metrics_panel(report[domain][name],f"{domain} | {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
