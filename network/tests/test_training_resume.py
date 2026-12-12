"""Regressões de retomada em fronteira de época e snapshots não retomáveis.

O ensaio de trajetória é CPU, num único processo e backend. Não certifica CUDA,
DDP nem equivalência entre máquinas diferentes.
"""
from __future__ import annotations

import json
import random
import signal
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from oceanatmo.checkpoint import (CheckpointManager, ExponentialMovingAverage,
                                  PreemptionGuard, read_verified_checkpoint)
from train import (build_scheduler, parse_args, resolve_run_checkpoint,
                   resolve_stats_path, set_seed, setup_distributed,
                   validate_resume_contract)


def components():
    model = torch.nn.Sequential(torch.nn.Linear(3, 5), torch.nn.Tanh(),
                                torch.nn.Dropout(0.25), torch.nn.Linear(5, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    cfg = SimpleNamespace(train=SimpleNamespace(warmup_fraction=0.05,
                                                min_lr=2e-5, learning_rate=2e-3))
    scheduler = build_scheduler(optimizer, 12, cfg)
    ema = ExponentialMovingAverage(model, 0.9)
    return model, optimizer, scheduler, ema


def epoch_step(model, optimizer, scheduler, ema):
    model.train()
    losses = []
    for _ in range(4):
        x = torch.randn(2, 3) + random.random() + float(np.random.uniform())
        y = torch.randn(2, 1)
        loss = (model(x) - y).square().mean()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        ema.update(model)
        losses.append(float(loss.detach()))
    return losses


def save_state(manager, parts, *, epoch=0, step=4, tag="last", complete=True,
               early_stop=2):
    model, optimizer, scheduler, ema = parts
    return manager.save(model=model, optimizer=optimizer, scheduler=scheduler,
                        scaler=None, ema=ema, epoch=epoch, global_step=step,
                        metrics={"val_crps": 0.2}, config_dict={"test": True},
                        sampler_epoch=epoch, tag=tag, epoch_complete=complete,
                        training_state={"epochs_without_improvement": early_stop})


def test_epoch_resume_reproduces_next_cpu_epoch_optimizer_ema_and_rng(tmp_path):
    set_seed(23)
    baseline = components()
    epoch_step(*baseline)
    mgr = CheckpointManager(tmp_path, data_ids={"LABEL_CONTRACT_ID": "test-v2"})
    mgr.best_value = 0.2
    path = save_state(mgr, baseline)
    expected_losses = epoch_step(*baseline)
    expected_next_random = (random.random(), np.random.uniform(), torch.rand(3))

    # Deliberadamente muda todos os estados antes de carregar o checkpoint.
    set_seed(999)
    resumed = components()
    resumed_manager = CheckpointManager(tmp_path, data_ids=mgr.data_ids)
    payload = resumed_manager.load(path, model=resumed[0], optimizer=resumed[1],
                                   scheduler=resumed[2], ema=resumed[3])
    actual_losses = epoch_step(*resumed)
    actual_next_random = (random.random(), np.random.uniform(), torch.rand(3))
    assert payload["epoch_complete"] is True
    assert payload["training_state"]["epochs_without_improvement"] == 2
    assert resumed_manager.best_value == 0.2
    assert actual_losses == expected_losses
    assert resumed[2].state_dict() == baseline[2].state_dict()
    assert actual_next_random[:2] == expected_next_random[:2]
    torch.testing.assert_close(actual_next_random[2], expected_next_random[2], rtol=0, atol=0)
    for key, value in baseline[0].state_dict().items():
        torch.testing.assert_close(resumed[0].state_dict()[key], value, rtol=0, atol=0)
    for key, value in baseline[3].shadow.items():
        torch.testing.assert_close(resumed[3].shadow[key], value, rtol=0, atol=0)
    for param, state in baseline[1].state_dict()["state"].items():
        for key, value in state.items():
            torch.testing.assert_close(resumed[1].state_dict()["state"][param][key],
                                       value, rtol=0, atol=0)


def test_checksum_rejected_before_deserialization(tmp_path, monkeypatch):
    mgr = CheckpointManager(tmp_path)
    path = save_state(mgr, components())
    with path.open("ab") as fh:
        fh.write(b"corruption")
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("deserializou antes de verificar"))
    with pytest.raises(RuntimeError, match="SHA-256 divergente"):
        read_verified_checkpoint(path)


def test_missing_manifest_rejected(tmp_path):
    path = tmp_path / "unverified.pt"
    path.touch()
    with pytest.raises(RuntimeError, match="Manifesto SHA-256 ausente"):
        read_verified_checkpoint(path)


def test_partial_snapshots_preserve_last_and_cannot_resume_training(tmp_path):
    parts = components()
    mgr = CheckpointManager(tmp_path, keep_last=2)
    last = save_state(mgr, parts)
    last_bytes = last.read_bytes()
    for step in (5, 6, 7):
        snapshot = save_state(mgr, parts, step=step, tag=f"step_{step:012d}", complete=False)
    assert last.read_bytes() == last_bytes
    assert len(list(tmp_path.glob("step_*.pt"))) == 2
    # Inferência aceita snapshots, treino não.
    mgr.load(snapshot, model=parts[0], ema=parts[3])
    with pytest.raises(RuntimeError, match="época completa"):
        mgr.load(snapshot, model=parts[0], optimizer=parts[1], ema=parts[3])
    with pytest.raises(ValueError, match="last é reservado"):
        save_state(mgr, parts, complete=False)


def test_epoch_rotation_survives_manager_restart_and_preserves_best(tmp_path):
    parts = components()
    mgr = CheckpointManager(tmp_path, keep_last=2)
    save_state(mgr, parts, tag="best_val_crps")
    for epoch in range(4):
        # Recria o gerente para testar rotação baseada em disco, não só memória.
        mgr = CheckpointManager(tmp_path, keep_last=2)
        save_state(mgr, parts, epoch=epoch, step=4 * (epoch + 1))
    archives = sorted(tmp_path.glob("epoch_*.pt"))
    assert len(archives) == 2
    assert read_verified_checkpoint(archives[-1])["epoch"] == 3
    assert read_verified_checkpoint(tmp_path / "last.pt")["epoch"] == 3
    assert (tmp_path / "best_val_crps.pt").exists()
    assert len(list(tmp_path.glob("epoch_*.json"))) == 2


def test_save_refuses_pending_gradients(tmp_path):
    parts = components()
    parts[0](torch.ones(2, 3)).sum().backward()
    with pytest.raises(RuntimeError, match="limite seguro"):
        save_state(CheckpointManager(tmp_path), parts, tag="step_1", complete=False)


def test_run_collision_and_missing_resume_fail_closed(tmp_path):
    run = tmp_path / "my_run"
    assert resolve_run_checkpoint(run, None) is None
    with pytest.raises(FileNotFoundError, match="Checkpoint solicitado"):
        resolve_run_checkpoint(run, "last")
    run.mkdir()
    (run / "last.pt").touch()
    with pytest.raises(FileExistsError, match="Experiência já existe"):
        resolve_run_checkpoint(run, None)
    assert resolve_run_checkpoint(run, "last") == run / "last.pt"
    foreign = tmp_path / "other.pt"
    foreign.touch()
    with pytest.raises(ValueError, match="pertencer"):
        resolve_run_checkpoint(run, str(foreign))


def test_explicit_stats_filename_is_not_rewritten(tmp_path):
    cfg = SimpleNamespace(paths=SimpleNamespace(stats_file=tmp_path / "norm_stats.npz"))
    chosen = tmp_path / "explicit-training-only.npz"
    chosen.touch()
    assert resolve_stats_path(cfg, 8, str(chosen)) == chosen
    assert resolve_stats_path(cfg, 8, None).name == "norm_stats_fold8.npz"
    with pytest.raises(FileNotFoundError, match="--stats"):
        resolve_stats_path(cfg, 8, str(tmp_path / "missing.npz"))


def test_ddp_is_rejected_before_backend_initialization(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(RuntimeError, match="DDP está bloqueado"):
        setup_distributed(SimpleNamespace())


def test_preemption_handler_only_sets_flag():
    guard = PreemptionGuard()
    try:
        guard._handle(signal.SIGTERM, None)
        assert guard.triggered
        assert guard.signal_number == signal.SIGTERM
        # Não há callback de serialização dentro do handler assíncrono.
        assert not hasattr(guard, "callback")
    finally:
        guard.close()


def test_execution_flags_and_resume_contract():
    args = parse_args(["--num-workers", "0", "--cache-bytes", "100000000",
                       "--accumulation-steps", "16", "--precision", "off"])
    assert (args.num_workers, args.cache_bytes, args.accumulation_steps, args.precision) == (
        0, 100000000, 16, "off")
    current = {"domain": {}, "split": {}, "model": {}, "fold": 8,
               "n_static_channels": 8, "label_contract_id": "v2", "smoke_limits": {},
               "data": {"history_days": 16, "cache_bytes": 1},
               "train": {"epochs": 100, "num_workers": 0, "amp_dtype": "off"}}
    saved = json.loads(json.dumps(current))
    saved["data"]["cache_bytes"] = 2
    saved["train"]["num_workers"] = 4
    validate_resume_contract(saved, current)
    saved["train"]["epochs"] = 5
    with pytest.raises(ValueError, match="Contrato de retomada diverge"):
        validate_resume_contract(saved, current)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requer CUDA; não simular aprovação GPU")
def test_ema_cpu_checkpoint_load_then_cuda_update(tmp_path):
    cpu_parts = components()
    epoch_step(*cpu_parts)
    path = save_state(CheckpointManager(tmp_path), cpu_parts)
    gpu_model = components()[0].cuda()
    gpu_ema = ExponentialMovingAverage(gpu_model, 0.9)
    CheckpointManager(tmp_path).load(path, model=gpu_model, ema=gpu_ema)
    assert all(t.is_cuda for t in gpu_ema.shadow.values())
    gpu_ema.update(gpu_model)
    assert all(torch.isfinite(t).all() for t in gpu_ema.shadow.values())
