#!/usr/bin/env python3
"""Lê janela real pequena, sem treinar e SEM gerar estatísticas para produção."""
from dataclasses import replace
from pathlib import Path
import argparse
import sys
import time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from config import get_config, DomainConfig
from oceanatmo.data_loader import WeatherWindowDataset
from oceanatmo.masks import build_evaluation_masks
from oceanatmo.normalization import Normalizer
from oceanatmo.reporting import write_report


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--env-mode",choices=["local","cluster"])
    ap.add_argument("--data-root")
    ap.add_argument("--issue",default="2010-06-15")
    ap.add_argument("--out",type=Path,help="relatório opcional; sem este argumento não grava arquivos")
    ap.add_argument("--model-forward", action="store_true",
                    help="verifica também a rede com uma janela real pequena, sem treino")
    args=ap.parse_args()
    started=time.perf_counter()
    cfg=get_config(args.env_mode,args.data_root)
    cfg=cfg.with_(domain=DomainConfig((-6,-10,-37,-33),(-7,-9,-36,-34)),
                  data=replace(cfg.data,history_days=3,slow_days=7,slow_block_days=4,ocean_months=4))
    # Deliberadamente NÃO salva nem autentica esta identidade como normalizador.
    norm=Normalizer(np.zeros((12,25)),np.ones((12,25)),np.zeros((12,5)),np.ones((12,5)),
                    np.zeros(12),np.ones(12),"diagnostic_identity_NOT_FOR_TRAINING",{"diagnostic":True})
    masks=build_evaluation_masks(cfg)
    ds=WeatherWindowDataset(cfg,[int(args.issue[:4])],norm,masks,return_numpy=True)
    index=ds.catalog.dates.index(args.issue)
    sample=ds[index]
    arrays={k:{"shape":list(v.shape),"finite":bool(np.isfinite(v).all())}
            for k,v in sample.items() if isinstance(v,np.ndarray)}
    if not all(v['finite'] for v in arrays.values()): raise ValueError("tensor com NaN/Inf no diagnóstico")
    next_issue=str(ds.axis.date(ds.axis.total))
    end=ds.inputs_for_issue(next_issue)
    assert 'y_rain_mm' not in end and 'y_class' not in end
    rain=sample['y_rain_mm']
    labels=sample['y_class']
    from config import RAIN_CLASS_BOUNDARIES_MM
    valid=sample['target_valid'].astype(bool)
    assert np.array_equal(labels[valid],np.digitize(rain[valid],RAIN_CLASS_BOUNDARIES_MM))
    report={"ok":True,"issue":args.issue,"next_day_inference_without_future_labels":next_issue,
            "arrays":arrays,"rain_classes_present":np.unique(labels).tolist(),
            "n_target_valid":int(valid.sum()),"seconds":time.perf_counter()-started,
            "scope":"loader pequeno com dados reais; sem treino/skill, sem stats aproveitáveis",
            "normalization":"identity diagnostic only; not saved"}
    report["static_channel_names"] = list(ds.static_channel_names)
    if args.model_forward:
        import torch
        from config import ATMO_CHANNELS, OCEAN_CHANNELS
        from oceanatmo.model import build_model
        from oceanatmo.losses import RainDistribution
        model = build_model(cfg, len(ATMO_CHANNELS), len(OCEAN_CHANNELS), ds.static.shape[0],
                            cfg.domain.target_slice_within_context()).eval()
        batch = {key: torch.from_numpy(value.copy()).unsqueeze(0)
                 for key, value in sample.items() if isinstance(value, np.ndarray)}
        with torch.inference_mode():
            raw = model(batch)
            distribution = RainDistribution(raw, cfg.model.mixture_components, cfg.model.mixture_family)
            if not all(torch.isfinite(x).all() for x in
                       (raw, distribution.mean_mm(), distribution.class_probabilities())):
                raise ValueError("rede produziu NaN/Inf na janela real pequena")
        report["model_forward"] = {"ok": True, "output_shape": list(raw.shape),
                                    "parameter_count": model.param_count["total"],
                                    "scope": "CPU, recorte/janelas reduzidos, pesos aleatórios; não é skill"}
    report["seconds"] = time.perf_counter() - started
    if args.out:
        write_report(args.out,report)
    print(report)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
