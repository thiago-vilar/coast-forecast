"""Falhas reproduzidas na revisão de entrega; sem rede, GPU ou dados externos."""
from dataclasses import replace
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from config import Config, Paths
from oceanatmo.metrics import (ProbabilityCutoffScanner, block_bootstrap_ratio_ci,
                               MetricAccumulator, contingency)
from oceanatmo.verification import (cutoff_calibration_years, PersistenceDistribution,
                                    ClimatologyDistribution)


@pytest.mark.parametrize("batch", [1, 2, 9, 16])
def test_cutoff_scan_never_broadcasts_batch_against_lead(batch):
    probability = torch.full((batch, 9, 1, 2, 3), .8)
    observed = torch.ones(batch, 9, 2, 3, dtype=torch.bool)
    scanner = ProbabilityCutoffScanner(np.array([.5, .9]))
    scanner.update(probability, observed, torch.ones(2, 3), observed)
    assert scanner.tables[.5].hits == batch * 9 * 2 * 3
    assert scanner.tables[.9].misses == batch * 9 * 2 * 3
    assert scanner.best() == .5


def test_cutoff_scan_rejects_empty_support_and_nonfinite_predictions():
    s = ProbabilityCutoffScanner()
    with pytest.raises(ValueError, match="nenhuma observação"):
        s.best()
    with pytest.raises(ValueError, match="probabilidade inválida"):
        s.update(torch.full((1, 1, 1, 1, 1), float("nan")),
                 torch.ones(1, 1, 1, 1, dtype=torch.bool), torch.ones(1, 1))
    with pytest.raises(ValueError, match="mesma forma"):
        contingency(torch.ones(2, 9, 1, 2, 3), torch.ones(1, 9, 1, 2, 3), torch.ones(2, 3))


@pytest.mark.parametrize("years,expected", [([2015, 2019], []), ([2020, 2021], []),
                                           ([2022, 2025], [2020, 2021])])
def test_cutoff_temporal_policy_never_uses_future_or_evaluated_labels(tmp_path, years, expected):
    cfg = Config("local", Paths(tmp_path, tmp_path / "runs", tmp_path / "artifacts"))
    assert cutoff_calibration_years(cfg, list(range(1960, 2015)), years) == expected
    assert cutoff_calibration_years(cfg, [2014], years, skip=True) == []
    with pytest.raises(ValueError, match="separada do treino"):
        cutoff_calibration_years(cfg, [2020], [2022])


def test_bootstrap_ratio_uses_sums_not_daily_ratios_and_is_repeatable():
    num = np.tile([1., 0.], 30)
    den = np.tile([1., 9.], 30)
    dates = np.arange("2022-01-01", "2022-03-02", dtype="datetime64[D]")
    result = block_bootstrap_ratio_ci(num, den, issue_dates=dates)
    assert result == pytest.approx((.1, .1))  # mean of daily ratios would be .5
    assert result == block_bootstrap_ratio_ci(num, den, issue_dates=dates)


def test_bootstrap_does_not_treat_30_gapped_issues_as_30_days():
    dates = np.datetime64("2022-01-01") + np.arange(60) * np.timedelta64(2, "D")
    assert np.isnan(block_bootstrap_ratio_ci(np.ones(60), np.ones(60), issue_dates=dates)).all()
    with pytest.raises(ValueError, match="únicas, ordenadas"):
        block_bootstrap_ratio_ci(np.ones(60), np.ones(60), issue_dates=dates[::-1])


def test_metrics_publish_daily_counts_that_reconcile_with_total():
    dates = np.arange("2022-01-01", "2022-03-02", dtype="datetime64[D]").astype(str).tolist()
    dist = PersistenceDistribution(torch.ones(60, 1, 1) * 10, 1)
    acc = MetricAccumulator((0,), (1.,))
    acc.update(dist, torch.ones(60, 1, 1, 1) * 10, torch.ones(1, 1),
               n_samples=1, issue_dates=dates)
    entry = acc.summary()["grid"]["D+0|>=1mm"]
    assert sum(entry["issue_contingencies"]["hits"]) == entry["hits"] == 60
    assert entry["csi_ci95"] == [1., 1.]


def test_neural_calibration_and_paired_evaluation_real_call_paths():
    from evaluate import calibrate_cutoffs, evaluate
    from test_smoke import tiny_config
    from oceanatmo.baselines import ClimatologyForecast
    cfg = tiny_config()
    class Model(torch.nn.Module):
        def forward(self, batch):
            return torch.zeros(batch["y_rain_mm"].shape[0], 9, 10, 1, 1)
    climatology = ClimatologyForecast((1., 10., 20., 50., 100.))
    climatology.table = {tau: np.full((366, 1, 1), .2 if tau <= 10 else 0., np.float32)
                         for tau in climatology.thresholds}
    climatology.mean_table = np.full((366, 1, 1), 2., np.float32)
    climatology.valid_table = np.ones((366, 1, 1), bool)
    batch = {"y_rain_mm": torch.ones(16, 9, 1, 1) * 10,
             "persistence_mm": torch.ones(16, 1, 1) * 10,
             "target_valid": torch.ones(16, 9, 1, 1), "persistence_valid": torch.ones(16, 1, 1),
             "regional_weights": torch.ones(16, 1, 1), "rmr_weights": torch.ones(16, 1, 1),
             "issue_date": [f"2020-06-{i:02d}" for i in range(1, 17)]}
    cutoffs = calibrate_cutoffs(Model(), [batch], cfg, "cpu", climatology, climatology.thresholds)
    assert cutoffs["climatology"] == pytest.approx(.2)
    report = evaluate(Model(), [batch], cfg, "cpu", climatology, n_samples=2, cutoffs=cutoffs)
    for domain in ("regional", "rmr"):
        for forecast in ("model", "persistence", "climatology"):
            assert report[domain][forecast]["n_valid"] == 16 * 9


@pytest.mark.parametrize("evaluation,expect_calibration", [(2002, False), (2006, True)])
def test_baselines_main_fits_climatology_and_scans_only_for_later_years(tmp_path, monkeypatch,
                                                                       evaluation, expect_calibration):
    from scripts import compute_baselines as script
    cfg = Config("local", Paths(tmp_path, tmp_path / "runs", tmp_path / "artifacts"))
    cfg = cfg.with_(split=replace(cfg.split, folds=((2000, 2001, 2002, 2003),),
                                  calibration_years=(2004, 2005), blind_test_years=(2006, 2007)))
    read_years = set()
    class Axis:
        def index(self, date):
            return int((date - np.datetime64("2000-01-01")) / np.timedelta64(1, "D"))
        def read_range(self, name, first, last, ys, xs):
            dates = np.datetime64("2000-01-01") + np.arange(first, last).astype("timedelta64[D]")
            read_years.update(int(str(d)[:4]) for d in dates)
            return np.full((last - first, 1, 1), .01, np.float32)
    axis = Axis()
    class Catalog:
        def __init__(self, years):
            self.dates = [f"{years[0]}-06-{i:02d}" for i in range(1, 17)]
            self.issues = [axis.index(np.datetime64(date)) for date in self.dates]
        def __len__(self): return len(self.issues)
    monkeypatch.setattr(script, "get_config", lambda *a, **k: cfg)
    monkeypatch.setattr(script, "StorePool", lambda *a, **k: None)
    monkeypatch.setattr(script, "DayAxis", lambda *a, **k: axis)
    monkeypatch.setattr(script, "build_catalog", lambda axis, years, *a: Catalog(years))
    monkeypatch.setattr(script, "build_evaluation_masks", lambda cfg: SimpleNamespace(
        regional_weights=np.ones((1, 1), np.float32), rmr_weights=np.ones((1, 1), np.float32), ids={}))
    monkeypatch.setattr(script, "print_metrics_panel", lambda *a: None)
    report_file = tmp_path / "baseline.json"
    assert script.main(["--fold", "0", "--years", str(evaluation), str(evaluation),
                        "--out", str(report_file), "--i-am-opening-the-blind-test"]) == 0
    result = json.loads(report_file.read_text(encoding="utf-8"))
    assert result["cutoff_calibration"]["years"] == ([2004, 2005] if expect_calibration else [])
    assert (2004 in read_years) == expect_calibration
    assert 2000 in read_years and 2001 in read_years
    assert "climatology" in result["regional"]


def test_static_channel_contract_rejects_missing_names_and_reordering():
    from oceanatmo.runtime import validate_static_channels
    names = ["latitude", "orography"]
    validate_static_channels({"static_channel_names": names, "n_static_channels": 2}, names, 2)
    for saved in ({"n_static_channels": 2},
                  {"static_channel_names": names[::-1], "n_static_channels": 2},
                  {"static_channel_names": names, "n_static_channels": 3}):
        with pytest.raises(RuntimeError, match="checkpoint incompatível"):
            validate_static_channels(saved, names, 2)


@pytest.mark.parametrize("field,env_name", [("era5_lsm.npy", "OAF_LSM_FILE"),
                                           ("era5_orography.npy", "OAF_OROGRAPHY_FILE")])
def test_unregistered_override_rejected_without_rewriting_any_cache(tmp_path, monkeypatch, field, env_name):
    from oceanatmo.deployment import verify_bundle
    from oceanatmo.invariants import file_sha256
    root = Path(__file__).resolve().parent.parent
    artifacts = tmp_path / "artifacts"
    shutil.copytree(root / "artifacts", artifacts)
    before = {p.relative_to(artifacts): file_sha256(p) for p in artifacts.rglob("*") if p.is_file()}
    source = tmp_path / field
    np.save(source, np.zeros((241, 481), np.float32))
    monkeypatch.setenv(env_name, str(source))
    cfg = Config("local", Paths(tmp_path, tmp_path / "runs", artifacts))
    with pytest.raises(ValueError, match="diverge do registro"):
        verify_bundle(cfg)
    assert before == {p.relative_to(artifacts): file_sha256(p) for p in artifacts.rglob("*") if p.is_file()}


def test_explicit_profile_honors_own_dotenv_but_not_other_profile(tmp_path, monkeypatch):
    import config
    for key in ("OAF_DATA_ROOT", "OAF_RUNS_ROOT", "OAF_ARTIFACTS_ROOT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(config, "_DOTENV", {"ENV_MODE": "cluster", "OAF_DATA_ROOT": str(tmp_path / "custom")})
    assert config.get_config("cluster", require_data=False).paths.data_root == tmp_path / "custom"
    assert config.get_config("local", require_data=False).paths.data_root != tmp_path / "custom"


def test_climatology_rejects_overlapping_fit_years():
    from oceanatmo.baselines import ClimatologyForecast
    model = ClimatologyForecast((1.,))
    model.fit_years = (2000, 2001)
    with pytest.raises(ValueError, match="contaminada"):
        model.validate_evaluation_years([2001, 2002])
    model.validate_evaluation_years([2002])


def test_cluster_rejects_existing_attempt_before_preparing_stats(tmp_path, monkeypatch):
    from scripts import run_cluster
    cfg = Config("cluster", Paths(tmp_path, tmp_path / "runs", tmp_path / "artifacts"))
    folder = cfg.paths.checkpoints / "existing"
    folder.mkdir(parents=True)
    (folder / "last.pt").touch()
    monkeypatch.setattr(run_cluster, "get_config", lambda *a, **k: cfg)
    monkeypatch.setattr(run_cluster, "check", lambda *a, **k: pytest.fail("preflight após colisão"))
    assert run_cluster.main(["--run-name", "existing"]) == 2


def test_training_set_pipeline_is_explicitly_diagnostic(monkeypatch, capsys):
    import run_pipeline
    monkeypatch.setattr(run_pipeline.subprocess, "run", lambda *a, **k: pytest.fail("processo no dry-run"))
    assert run_pipeline.main(["--run-name", "dry", "--evaluate-training-set", "--dry-run"]) == 0
    lines = capsys.readouterr().out.splitlines()
    diagnostic = next(line for line in lines if line.startswith("training_set:"))
    assert all(flag in diagnostic for flag in ("--in-sample", "--skip-climatology", "--skip-cutoff-scan"))


def test_passos_bash_blocks_parse_without_executing_them():
    import os
    import re
    import subprocess
    if os.name == "nt":
        bash = Path("C:/Program Files/Git/bin/bash.exe")
        if not bash.is_file():
            pytest.skip("Git Bash não disponível para verificação sintática local")
    else:
        bash = shutil.which("bash")
        if not bash:
            pytest.skip("Bash não disponível")
    root = Path(__file__).resolve().parent.parent
    document = (root / "PASSOS.md").read_text(encoding="utf-8")
    blocks = re.findall(r"~~~bash\n(.*?)\n~~~", document, flags=re.DOTALL)
    assert len(blocks) == 6
    assert 'exec 9>"$1/runs/logs/execucao.lock"' in blocks[2]
    assert 'exec 9>"$1/runs/logs/execucao.lock"' in blocks[4]
    for number, code in enumerate(blocks, 1):
        result = subprocess.run([str(bash), "-n"], input=code, text=True,
                                encoding="utf-8", capture_output=True, timeout=10)
        assert result.returncode == 0, f"bloco {number}: {result.stderr}"
