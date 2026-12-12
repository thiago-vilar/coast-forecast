"""Integração local com dados sintéticos; resultados NÃO são habilidade meteorológica."""
from dataclasses import replace
import json
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from test_smoke import tiny_config, fake_batch
from oceanatmo.baselines import ClimatologyForecast
from oceanatmo.reporting import json_safe, print_training_panel, write_report


def test_climatology_calendar_and_forecast_lead_alignment():
    c = ClimatologyForecast((1,10,20,50,100), smooth_days=0)
    assert c.date_index("2019-03-01") == c.date_index("2020-03-01") == 60
    c.table = {t: np.arange(366, dtype=np.float32)[:,None,None] / 366 for t in c.thresholds}
    c.mean_table = np.arange(366, dtype=np.float32)[:,None,None]
    c.valid_table = np.ones((366,1,1), bool)
    mean = c.mean_mm(np.array(["2019-02-28"], dtype="datetime64[D]"), 3)
    assert mean[0,:,0,0,0].tolist() == [58,60,61]
    assert c.exceedance(np.array(["2020-02-28"], dtype="datetime64[D]"),3,1).shape == (1,3,1,1,1)
    probs = c.class_probabilities(np.array(["2020-02-28"], dtype="datetime64[D]"),3)
    assert np.allclose(probs.sum(2),1)


@pytest.mark.parametrize("interrupt_after_validation", [False, True])
def test_train_main_saves_epochs_and_prints_panel(monkeypatch, capsys, interrupt_after_validation):
    import train
    cfg = tiny_config()
    cfg = cfg.with_(train=replace(cfg.train, epochs=2, accumulation_steps=1, amp_dtype="off"))
    cfg.paths.ensure()
    cfg.paths.stats_file.with_name("norm_stats_fold0.npz").touch()
    inputs = fake_batch(cfg, n_static=8)
    class Dataset:
        static = np.zeros((8,*cfg.domain.context_shape()),np.float32)
        static_channel_names = tuple(f"synthetic_{i}" for i in range(8))
        def __len__(self): return 2
    class Sampler:
        epoch = 0
        def __len__(self): return 1
        def set_epoch(self, epoch): self.epoch=epoch
    class Loader:
        dataset = Dataset()
        def __iter__(self): yield inputs
    ids = {"INVENTORY_ID":"inventory:test", "inventory_inspection":"metadata_full",
           "landmask_provisional":True, "OROGRAPHY_ID":"orography:missing",
           "rmr_provisional":True, "invariants_verified":False}
    monkeypatch.setattr(train, "get_config", lambda *a, **k:cfg)
    monkeypatch.setattr(train, "build_evaluation_masks", lambda c:SimpleNamespace(ids=ids))
    monkeypatch.setattr(train.Normalizer,"load",lambda p:SimpleNamespace(stats_id="stats:test",validate_contract=lambda *a,**k:None))
    monkeypatch.setattr(train,"build_dataloader",lambda *a,**k:(Loader(),Dataset(),Sampler()))
    if interrupt_after_validation:
        guard = train.PreemptionGuard()
        monkeypatch.setattr(train, "PreemptionGuard", lambda: guard)
        original_validate = train.validate
        def interrupt_after(*a, **k):
            result = original_validate(*a, **k)
            guard.triggered = True
            return result
        monkeypatch.setattr(train, "validate", interrupt_after)
    argv=["train.py","--fold","0","--run-name","integration","--allow-provisional-artifacts"]
    monkeypatch.setattr("sys.argv",argv)
    assert train.main()==(3 if interrupt_after_validation else 0)
    text = capsys.readouterr().out
    assert "PAINEL TECNICO" in text and "NAO EXECUTADO por train.py" in text
    assert "C5:" in text and ">=100" in text and "ULTIMA EPOCA" in text
    from oceanatmo.checkpoint import read_verified_checkpoint
    folder=cfg.paths.checkpoints/"integration"
    last=read_verified_checkpoint(folder/"last.pt")
    if interrupt_after_validation:
        assert last["epoch_complete"] and last["epoch"] == 0
        assert (folder/"best_val_crps.pt").is_file()
        return
    assert last['epoch_complete'] and last['epoch']==1 and last['global_step']==2
    assert (folder/"best_val_crps.pt").is_file()
    report=json.loads((cfg.paths.logs/"integration_summary.json").read_text(encoding="utf-8"))
    assert report['blind_test_status']=="not_executed_by_train"
    assert report['last_epoch']['validation_metrics']['n_valid']>0
    monkeypatch.setattr("sys.argv",argv+["--resume","last"])
    assert train.main()==0
    assert read_verified_checkpoint(folder/"last.pt")['global_step']==2

    # O mesmo checkpoint realmente percorre os entrypoints de avaliação e previsão.
    import evaluate as evaluator
    import predict as predictor
    first_validation_year = cfg.split.folds[0][2]
    issue = f"{first_validation_year}-06-15"
    inputs["issue_date"] = [issue, f"{first_validation_year}-06-16"]
    inputs["persistence_mm"] = torch.ones(2, *cfg.domain.target_shape()) * 5
    inputs["persistence_valid"] = torch.ones_like(inputs["persistence_mm"])
    normalizer = SimpleNamespace(stats_id="stats:test", validate_contract=lambda *a, **k: None)
    for module in (evaluator, predictor):
        monkeypatch.setattr(module, "get_config", lambda *a, **k: cfg)
        monkeypatch.setattr(module, "build_evaluation_masks", lambda c: SimpleNamespace(ids=ids))
        monkeypatch.setattr(module, "load_matching_normalizer", lambda *a: (cfg.paths.stats_file, normalizer))
    monkeypatch.setattr(evaluator, "build_dataloader", lambda *a, **k: (Loader(), Dataset(), Sampler()))
    out = cfg.paths.logs / "evaluation.json"
    assert evaluator.main(["--checkpoint", str(folder / "best_val_crps.pt"),
        "--years", str(first_validation_year), str(first_validation_year),
        "--out", str(out), "--skip-climatology", "--skip-cutoff-scan", "--n-samples", "2"]) == 0
    evaluated = json.loads(out.read_text(encoding="utf-8"))
    assert evaluated["regional"]["model"]["n_valid"] > 0
    assert evaluated["cutoff_calibration"]["method"] == "fixed_0.5"
    class InferenceDataset(Dataset):
        def inputs_for_issue(self, date):
            return {key: value[0] for key, value in inputs.items()
                    if key not in ("y_rain_mm", "target_valid", "issue_date")}
    monkeypatch.setattr(predictor, "WeatherWindowDataset", lambda *a, **k: InferenceDataset())
    forecast = cfg.paths.forecasts / "forecast.npz"
    monkeypatch.setattr("sys.argv", ["predict.py", "--checkpoint", str(folder / "best_val_crps.pt"),
                                    "--date", issue, "--out", str(forecast)])
    assert predictor.main() == 0
    with np.load(forecast, allow_pickle=False) as result:
        assert result["expected_rain_mm"].shape == (9, *cfg.domain.target_shape())
        assert np.isfinite(result["expected_rain_mm"]).all()
        assert np.allclose(result["class_probability"].sum(1), 1, atol=1e-6)


def test_evaluation_pairs_domains_and_baselines_without_future_inputs():
    from evaluate import evaluate
    from oceanatmo.model import build_model
    cfg=tiny_config()
    batch=fake_batch(cfg,n_static=8)
    batch['issue_date']=['2000-01-01','2000-01-02']
    batch['persistence_mm']=torch.ones(2,*cfg.domain.target_shape())*5
    batch['persistence_valid']=torch.ones_like(batch['persistence_mm'])
    batch['persistence_valid'][:,0,0]=0
    batch['target_valid'][:,:,1,1]=0
    model=build_model(cfg,25,5,8,cfg.domain.target_slice_within_context())
    result=evaluate(model,[batch],cfg,"cpu",n_samples=2)
    for domain in ('regional','rmr'):
        assert result[domain]['model']['n_valid']==result[domain]['persistence']['n_valid']
        assert 'rpss' in result[domain]['skill']['persistence']
    assert result['catalog']['issue_count']==2


def test_report_uses_null_for_not_estimable_and_config_resolves_without_data(tmp_path):
    from config import get_config
    cfg=get_config("cluster", data_root=tmp_path/"not-mounted",require_data=False)
    assert cfg.paths.data_root==tmp_path/"not-mounted"
    out=tmp_path/"report.json"
    write_report(out,{"unavailable":float('nan'),"infinite":float('inf'),"valid":0})
    assert json.loads(out.read_text())=={'unavailable':None,'infinite':None,'valid':0}


def test_pipeline_dry_run_never_calls_process(monkeypatch,capsys):
    import run_pipeline
    monkeypatch.setattr(run_pipeline.subprocess,'run',lambda *a,**k:pytest.fail('dry-run executed a process'))
    assert run_pipeline.main(['--run-name','dry','--dry-run','--with-blind-test','--evaluate-training-set'])==0
    out=capsys.readouterr().out
    assert '--i-am-opening-the-blind-test' in out
    assert 'training_set:' in out and 'validation:' in out


def test_official_mask_input_change_invalidates_cache_and_nan_rejected(tmp_path):
    from oceanatmo.masks import build_land_fraction
    field=np.ones((241,481),np.float32)
    source=tmp_path/'lsm.npy'
    np.save(source,field)
    a, first=build_land_fraction(tmp_path,tmp_path/'artifacts',source)
    field[0,0]=0.25
    np.save(source,field)
    b, second=build_land_fraction(tmp_path,tmp_path/'artifacts',source)
    assert b[0,0]==.25 and first['sha256']!=second['sha256']
    field[0,0]=np.nan
    np.save(source,field)
    with pytest.raises(ValueError,match="finito"):
        build_land_fraction(tmp_path,tmp_path/'artifacts',source)


def test_geojson_is_not_replaced_by_envelope(tmp_path):
    from oceanatmo.invariants import read_rmr_geometry
    path=tmp_path/'geometry.geojson'
    payload={'type':'Polygon','coordinates':[[[-35,-8],[-34.9,-8],[-35,-7.9],[-35,-8]]]}
    path.write_text(json.dumps(payload))
    geometry=read_rmr_geometry(path)
    assert geometry.area==pytest.approx(.005)
    assert json.loads(path.read_text())==payload


def test_frozen_mask_uses_polygon_and_detects_weight_tamper(tmp_path,monkeypatch):
    from config import Config,Paths
    import oceanatmo.masks as masks
    cfg=Config('local',Paths(tmp_path,tmp_path/'runs',tmp_path/'artifacts'))
    invariants=cfg.paths.artifacts_root/'invariants'
    invariants.mkdir(parents=True)
    geometry={'type':'Polygon','coordinates':[[[-35.1,-8.1],[-35.,-8.1],[-35.,-8.],[-35.1,-8.1]]]}
    (invariants/'rmr.geojson').write_text(json.dumps(geometry))
    land=np.ones((241,481),np.float32)
    manifest={'shape':[241,481],'sha256':masks.sha256_array(land),'provisional':True,'source':{'kind':'test'}}
    monkeypatch.setattr(masks,'build_land_fraction',lambda *a,**k:(land,manifest))
    monkeypatch.setattr(masks,'build_ocean_input_mask',lambda *a,**k:np.zeros_like(land,dtype=bool))
    result=masks.build_evaluation_masks(cfg)
    assert np.count_nonzero(result.rmr_weights)==1
    assert result.rmr_weights.sum()==pytest.approx(1)
    frozen=masks.freeze_evaluation_masks(cfg,result)
    masks.verify_frozen_masks(cfg,result)
    with np.load(frozen) as z: fields={k:z[k] for k in z.files}
    fields['rmr_weights']=fields['rmr_weights']*.5
    np.savez(frozen,**fields)
    with pytest.raises(ValueError,match='adulterado'):
        masks.verify_frozen_masks(cfg,result)


def test_gradient_checkpoint_and_dynamic_ocean_mask_backward():
    from oceanatmo.model import build_model
    cfg=tiny_config()
    batch=fake_batch(cfg,n_static=8,batch=1)
    batch['ocean_time_valid']=batch['ocean_input_mask'][:,None].expand(-1,cfg.data.ocean_months,-1,-1,-1).clone()
    batch['ocean_time_valid'][:,0]=0
    model=build_model(cfg,25,5,8,cfg.domain.target_slice_within_context())
    output=model(batch,use_checkpoint=True)
    output.square().mean().backward()
    assert torch.isfinite(output).all()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_entrypoints_run_from_another_directory(tmp_path):
    import os, subprocess, sys
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    env = {**os.environ, 'ENV_MODE': 'cluster', 'OAF_DATA_ROOT': str(tmp_path/'no-dataset'),
           'OAF_RUNS_ROOT': str(tmp_path/'runs'), 'OAF_ARTIFACTS_ROOT': str(root/'artifacts'),
           'PYTHONPATH': '', 'PYTHONIOENCODING': 'utf-8', 'PYTHONDONTWRITEBYTECODE': '1'}
    for arguments in (['train.py', '--help'], ['evaluate.py', '--help'],
                      ['scripts/preflight.py', '--stage', 'transfer']):
        result = subprocess.run([sys.executable, str(root/arguments[0]), *arguments[1:]],
                                cwd=tmp_path, env=env, capture_output=True, text=True,
                                encoding='utf-8', timeout=30)
        assert result.returncode == 0, result.stdout + result.stderr
