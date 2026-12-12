"""Regressões da entrega: usa invariantes pequenos, nunca varre os dados de treino."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from config import Config, Paths
from oceanatmo.deployment import verify_bundle
ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def bundle(tmp_path):
    artifacts = tmp_path / "artifacts"
    for folder in ("inventory", "invariants", "masks"):
        shutil.copytree(ROOT / "artifacts" / folder, artifacts / folder)
    return Config("cluster", Paths(tmp_path / "data-not-mounted", tmp_path / "runs", artifacts))


def test_transfer_allows_absent_stats_but_train_requires_final_stats(bundle):
    report = verify_bundle(bundle)
    assert report["stats_pending"] and report["ids"]["invariants_verified"]
    assert report["rmr_weight_sum"] == pytest.approx(1)
    with pytest.raises(FileNotFoundError, match="normalização final ausente"):
        verify_bundle(bundle, require_stats=True)


def test_bundle_rejects_changed_orography_units(bundle):
    path = bundle.paths.artifacts_root / "invariants" / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["orography_output_units"] = "m2_s2"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="metros"):
        verify_bundle(bundle)


def test_bundle_rejects_self_consistent_but_wrong_frozen_weights(bundle):
    from oceanatmo.masks import sha256_array
    path = bundle.paths.artifacts_root / "masks" / "evaluation.npz"
    with np.load(path, allow_pickle=False) as data:
        fields = {key: data[key].copy() for key in data.files}
    fields["rmr_weights"] = np.roll(fields["rmr_weights"], 1, axis=0)
    manifest = json.loads(str(fields["manifest"]))
    manifest["arrays"]["rmr_weights"] = sha256_array(fields["rmr_weights"])
    fields["manifest"] = np.array(json.dumps(manifest))
    np.savez(path, **fields)
    with pytest.raises(ValueError, match="diverge dos invariantes atuais"):
        verify_bundle(bundle)


def test_missing_mask_does_not_trigger_proxy_or_zarr_reads(bundle, monkeypatch):
    import oceanatmo.masks as masks
    monkeypatch.setattr(masks, "StorePool", lambda *a, **k: pytest.fail("leitura de dados indevida"))
    (bundle.paths.artifacts_root / "masks" / "land_fraction.npz").unlink()
    with pytest.raises(FileNotFoundError):
        verify_bundle(bundle)


def test_complete_folder_runs_without_source_data_and_keeps_artifact_bytes(tmp_path):
    import os
    copied = tmp_path / "deep_learning_forecast"
    shutil.copytree(ROOT, copied, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", "dist"))
    # Versão pública: o .env não é distribuído; o servidor parte do exemplo de cluster.
    (copied / ".env").write_text((copied / ".env.cluster.example").read_text(encoding="utf-8"), encoding="utf-8")
    for source in (ROOT / "artifacts").rglob("*"):
        if source.is_file():
            assert source.read_bytes() == (copied / source.relative_to(ROOT)).read_bytes()
    from oceanatmo.invariants import file_sha256
    artifact_hashes = {p.relative_to(copied): file_sha256(p)
                      for p in (copied / "artifacts").rglob("*") if p.is_file()}
    before = {p.relative_to(copied) for p in copied.rglob("*") if p.is_file()}
    env = {**os.environ, "PYTHONPATH": "", "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1",
           "ENV_MODE": "cluster", "OAF_DATA_ROOT": str(tmp_path / "no-data"),
           "OAF_ARTIFACTS_ROOT": str(copied / "artifacts"), "OAF_RUNS_ROOT": str(copied / "runs")}
    # A pasta copiada funciona fora do diretório de origem; a conferência não cria resíduos.
    result = subprocess.run([sys.executable, str(copied / "scripts/prepare_transfer.py")],
                            cwd=tmp_path, env=env, capture_output=True, text=True,
                            encoding="utf-8", timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASTA PRONTA PARA TRANSFERIR" in result.stdout
    after = {p.relative_to(copied) for p in copied.rglob("*") if p.is_file()}
    assert before == after
    assert "ENV_MODE=cluster" in (copied / ".env").read_text(encoding="utf-8")
    result = subprocess.run([sys.executable, str(copied / "scripts/preflight.py"),
                             "--stage", "transfer", "--env-mode", "cluster",
                             "--out", str(tmp_path / "report.json")],
                            cwd=tmp_path, env=env, capture_output=True, text=True,
                            encoding="utf-8", timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["artifacts"]["ids"]["invariants_verified"]
    assert artifact_hashes == {p.relative_to(copied): file_sha256(p)
                              for p in (copied / "artifacts").rglob("*") if p.is_file()}


def test_cluster_launcher_dry_run_never_starts_preparation(monkeypatch, capsys):
    from scripts import run_cluster
    monkeypatch.setattr(run_cluster, "check", lambda *a, **k: pytest.fail("preflight no dry-run"))
    monkeypatch.setattr(run_cluster, "run", lambda *a, **k: pytest.fail("execução no dry-run"))
    assert run_cluster.main(["--run-name", "dry", "--resume", "--dry-run"]) == 0
    text = capsys.readouterr().out
    assert "--resume last" in text and "--data-root /path/to/data_zarr" in text


@pytest.mark.parametrize("stats_pending", [True, False])
def test_cluster_launcher_prepares_only_missing_stats(monkeypatch, tmp_path, stats_pending):
    from scripts import run_cluster
    cfg = Config("cluster", Paths(tmp_path / "data", tmp_path / "runs", tmp_path / "artifacts"))
    monkeypatch.setattr(run_cluster, "ROOT", tmp_path)
    monkeypatch.setattr(run_cluster, "get_config", lambda *a, **k: cfg)
    events = []
    def preflight(c, stage, fold, **kwargs):
        events.append(stage)
        assert kwargs["require_cuda"]
        return {"ok": True, "artifacts": {"stats_pending": stats_pending}}
    monkeypatch.setattr(run_cluster, "check", preflight)
    monkeypatch.setattr(run_cluster, "run", lambda cmd: events.append(Path(cmd[2]).name))
    assert run_cluster.main(["--run-name", "test"]) == 0
    expected = ["transfer"] + (["build_stats.py"] if stats_pending else []) + ["train", "run_pipeline.py"]
    assert events == expected


def test_cluster_launcher_stops_before_training_when_preparation_fails(monkeypatch, tmp_path):
    from scripts import run_cluster
    cfg = Config("cluster", Paths(tmp_path / "data", tmp_path / "runs", tmp_path / "artifacts"))
    monkeypatch.setattr(run_cluster, "ROOT", tmp_path)
    monkeypatch.setattr(run_cluster, "get_config", lambda *a, **k: cfg)
    monkeypatch.setattr(run_cluster, "check", lambda *a, **k: {"ok": False, "errors": ["CUDA ausente"]})
    monkeypatch.setattr(run_cluster, "run", lambda *a: pytest.fail("treino após falha"))
    assert run_cluster.main(["--run-name", "test"]) == 2
