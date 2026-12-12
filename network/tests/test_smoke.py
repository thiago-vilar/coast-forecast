"""Testes de contrato que bloqueiam o treino.

Rodam sem os stores Zarr: constroem um lote sintético com as formas exatas do
loader. Os testes que dependem dos dados reais estão em ``test_data_contract.py``
e só rodam onde ``OAF_DATA_ROOT`` aponta para a base.

    python -m pytest tests/ -v        (ou)      python tests/test_smoke.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


_TEMP_DIRS = []  # TemporaryDirectory limpa somente os diretórios criados por estes testes.


def tiny_config():
    """Configuração mínima: domínio pequeno para caber num teste de CPU."""
    owner = tempfile.TemporaryDirectory(prefix="oaf_test_")
    _TEMP_DIRS.append(owner)
    tmp = Path(owner.name)
    (tmp / "data").mkdir()
    from config import Config, Paths, DomainConfig, DataConfig, ModelConfig, TrainConfig
    cfg = Config("local", Paths(tmp / "data", tmp / "runs", tmp / "artifacts"))
    return cfg.with_(
        domain=DomainConfig(context_bbox=(10.0, -10.0, -50.0, -30.0),
                            target_bbox=(-2.0, -6.0, -42.0, -38.0)),
        data=DataConfig(history_days=3, slow_days=7, slow_block_days=4,
                        lead_days=tuple(range(0, 9)), ocean_months=4),
        model=ModelConfig(encoder_channels=(16, 24, 32, 48, 64),
                          convlstm_scales=(2, 3, 4), convlstm_hidden=(32, 48, 64),
                          graph_blocks=2, ocean_latent_channels=64,
                          ocean_channels_enc=(8, 16, 32), mixture_components=3),
        train=TrainConfig(batch_size=2, num_workers=0))


def fake_batch(cfg, n_atmo=25, n_ocean=5, n_static=6, batch=2):
    h, w = cfg.domain.context_shape()
    ht, wt = cfg.domain.target_shape()
    t, s, m = cfg.data.history_days, 1, cfg.data.ocean_months
    n_slow = (cfg.data.slow_days - cfg.data.history_days) // cfg.data.slow_block_days
    g = torch.Generator().manual_seed(0)
    return {
        "x_fast": torch.randn(batch, t, n_atmo, h, w, generator=g),
        "x_slow": torch.randn(batch, n_slow, n_atmo, h, w, generator=g),
        "x_ocean": torch.randn(batch, m, n_ocean, h, w, generator=g),
        "x_static": torch.randn(batch, n_static, h, w, generator=g),
        "ocean_age_days": torch.rand(batch, m, generator=g) * 400,
        "calendar": torch.randn(batch, 4, generator=g),
        "ocean_input_mask": (torch.rand(batch, 1, h, w, generator=g) > 0.3).float(),
        "y_rain_mm": (torch.rand(batch, len(cfg.data.lead_days), ht, wt,
                                 generator=g) ** 4) * 60,
        "target_valid": torch.ones(batch, len(cfg.data.lead_days), ht, wt),
        "land_fraction": torch.rand(batch, ht, wt, generator=g),
        "regional_weights": torch.full((batch, ht, wt), 1.0 / (ht * wt)),
        "rmr_weights": torch.full((batch, ht, wt), 1.0 / (ht * wt)),
    }


# --------------------------------------------------------------------------- testes
def test_config_geometry():
    cfg = tiny_config()
    a, b, c, d = cfg.domain.context_index()
    assert b > a and d > c, "índices de contexto invertidos"
    ys, xs = cfg.domain.target_slice_within_context()
    h, w = cfg.domain.context_shape()
    ht, wt = cfg.domain.target_shape()
    assert 0 <= ys.start < ys.stop <= h, "recorte-alvo fora do contexto (lat)"
    assert 0 <= xs.start < xs.stop <= w, "recorte-alvo fora do contexto (lon)"
    assert ys.stop - ys.start == ht and xs.stop - xs.start == wt
    print(f"  contexto {h}x{w} | alvo {ht}x{wt} em {ys}, {xs}")


def test_catalog_never_crosses_split_with_labels():
    from oceanatmo.data_loader import build_catalog

    class Axis:
        first_date = np.datetime64("2000-01-01")
        total = 731

        def index(self, date):
            return int((date - self.first_date) / np.timedelta64(1, "D"))

        def date(self, index):
            return self.first_date + np.timedelta64(index, "D")

    cfg = tiny_config()
    catalog = build_catalog(Axis(), [2000], cfg, embargo_days=0)
    last_issue = Axis().date(catalog.issues[-1])
    last_label = last_issue + np.timedelta64(max(cfg.data.lead_days), "D")
    assert str(last_label) <= "2000-12-31"
    print(f"  última emissão {last_issue}; último rótulo {last_label}")


def test_model_forward_backward():
    cfg = tiny_config()
    from oceanatmo.model import build_model
    from config import ATMO_CHANNELS, OCEAN_CHANNELS
    model = build_model(cfg, len(ATMO_CHANNELS), len(OCEAN_CHANNELS), 6,
                        cfg.domain.target_slice_within_context())
    batch = fake_batch(cfg)
    raw = model(batch)
    ht, wt = cfg.domain.target_shape()
    expected = (2, len(cfg.data.lead_days), 1 + 3 * cfg.model.mixture_components, ht, wt)
    assert tuple(raw.shape) == expected, f"forma da saída {tuple(raw.shape)} != {expected}"
    assert torch.isfinite(raw).all(), "saída com NaN/Inf"
    raw.sum().backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads, "nenhum gradiente propagado"
    assert all(torch.isfinite(g).all() for g in grads), "gradiente com NaN"
    print(f"  saída {tuple(raw.shape)} | {model.param_count['total']/1e6:.2f} M parâmetros")


def test_ablation_flags():
    cfg = tiny_config()
    from oceanatmo.model import build_model
    from config import ATMO_CHANNELS, OCEAN_CHANNELS, ModelConfig
    from dataclasses import asdict
    for flags in ({"use_ocean": False}, {"use_graph": False},
                  {"use_recurrence": False},
                  {"use_ocean": False, "use_graph": False}):
        m = asdict(cfg.model); m.update(flags)
        c = cfg.with_(model=ModelConfig(**m))
        model = build_model(c, len(ATMO_CHANNELS), len(OCEAN_CHANNELS), 6,
                            c.domain.target_slice_within_context())
        out = model(fake_batch(c))
        assert torch.isfinite(out).all()
        print(f"  {flags} -> {model.param_count['total']/1e6:.2f} M ok")


def test_distribution_monotone_and_finite():
    cfg = tiny_config()
    from oceanatmo.losses import RainDistribution
    from config import EXCEEDANCE_THRESHOLDS_MM
    raw = torch.randn(2, 9, 10, 5, 4)
    for family in ("gamma", "lognormal"):
        dist = RainDistribution(raw, 3, family)
        probs = [dist.exceedance(t) for t in EXCEEDANCE_THRESHOLDS_MM]
        for a, b in zip(probs, probs[1:]):
            assert (a >= b - 1e-5).all(), f"excedência não monótona em {family}"
        assert all(torch.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
                   for p in probs)
        assert torch.isfinite(dist.mean_mm()).all()
        samples = dist.quantile_samples(8)
        assert samples.shape[0] == 8 and (samples >= 0).all()
        print(f"  {family}: monótona, finita, amostras {tuple(samples.shape)}")


def test_softmax_only_on_mixture_weights():
    """Contrato do painel: os pesos da mistura somam 1; excedências não."""
    from oceanatmo.losses import RainDistribution
    raw = torch.randn(2, 9, 10, 5, 4)
    dist = RainDistribution(raw, 3, "gamma")
    weights = dist.log_w.exp().sum(dim=2)
    assert torch.allclose(weights, torch.ones_like(weights), atol=1e-5)
    print("  pesos da mistura somam 1 (único Softmax da rede)")


def test_loss_and_metrics():
    cfg = tiny_config()
    from oceanatmo.losses import ForecastLoss, RainDistribution
    from oceanatmo.metrics import MetricAccumulator
    from config import EXCEEDANCE_THRESHOLDS_MM
    batch = fake_batch(cfg)
    ht, wt = cfg.domain.target_shape()
    raw = torch.randn(2, len(cfg.data.lead_days), 10, ht, wt, requires_grad=True)
    loss_fn = ForecastLoss(cfg, EXCEEDANCE_THRESHOLDS_MM)
    total, parts = loss_fn(raw, batch)
    assert torch.isfinite(total), f"loss não finita: {parts}"
    total.backward()
    assert torch.isfinite(raw.grad).all(), "gradiente da loss com NaN"

    dist = RainDistribution(raw.detach(), 3, "gamma")
    acc = MetricAccumulator(leads=tuple(cfg.data.lead_days),
                            thresholds=EXCEEDANCE_THRESHOLDS_MM)
    acc.update(dist, batch["y_rain_mm"].unsqueeze(2), batch["regional_weights"])
    summary = acc.summary()
    key = f"D+0|>=1mm"
    assert key in summary["grid"]
    entry = summary["grid"][key]
    assert 0 <= entry["csi"] <= 1 or np.isnan(entry["csi"])
    assert np.isfinite(summary["crps"])
    print(f"  loss {float(total):.4f} | CRPS {summary['crps']:.4f} | "
          f"CSI D0/1mm {entry['csi']:.3f} | piso sempre-seco "
          f"{entry['always_dry_accuracy']:.3f}")


def test_checkpoint_roundtrip():
    cfg = tiny_config()
    from oceanatmo.model import build_model
    from oceanatmo.checkpoint import CheckpointManager, ExponentialMovingAverage
    from config import ATMO_CHANNELS, OCEAN_CHANNELS
    model = build_model(cfg, len(ATMO_CHANNELS), len(OCEAN_CHANNELS), 6,
                        cfg.domain.target_slice_within_context())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    ema = ExponentialMovingAverage(model, 0.99)
    ids = {"LANDMASK_ID": "landmask:abc", "REGIONAL_ID": "regional:def"}
    mgr = CheckpointManager(cfg.paths.checkpoints / "t", data_ids=ids)
    path = mgr.save(model=model, optimizer=opt, scheduler=None, scaler=None, ema=ema,
                    epoch=3, global_step=42, metrics={"val_crps": 0.5},
                    config_dict={"x": 1}, sampler_epoch=3, tag="last")
    assert path.exists() and path.with_suffix(".json").exists()

    model2 = build_model(cfg, len(ATMO_CHANNELS), len(OCEAN_CHANNELS), 6,
                         cfg.domain.target_slice_within_context())
    mgr2 = CheckpointManager(path.parent, data_ids=ids)
    payload = mgr2.load(path, model=model2, ema=ExponentialMovingAverage(model2, 0.99))
    assert payload["epoch"] == 3 and payload["global_step"] == 42
    for (k, a), (_, b) in zip(model.state_dict().items(), model2.state_dict().items()):
        assert torch.equal(a, b), f"peso divergente após retomada: {k}"

    # o guarda de identidade tem de recusar máscara diferente
    mgr3 = CheckpointManager(path.parent, data_ids={"LANDMASK_ID": "landmask:OUTRO"})
    try:
        mgr3.load(path, model=model2)
        raise AssertionError("deveria recusar identidades divergentes")
    except RuntimeError as exc:
        assert "divergem" in str(exc)
    print("  gravação atômica, retomada exata e guarda de identidade ok")


def test_ocean_gate_starts_neutral():
    """O acoplamento começa em zero: no passo 0 a rede é a atmosfera pura."""
    cfg = tiny_config()
    from oceanatmo.model import build_model
    from config import ATMO_CHANNELS, OCEAN_CHANNELS, ModelConfig
    from dataclasses import asdict
    model = build_model(cfg, len(ATMO_CHANNELS), len(OCEAN_CHANNELS), 6,
                        cfg.domain.target_slice_within_context())
    model.eval()
    batch = fake_batch(cfg)
    with torch.no_grad():
        a = model(batch)
        batch2 = dict(batch)
        batch2["x_ocean"] = torch.randn_like(batch["x_ocean"]) * 5
        b = model(batch2)
    assert torch.allclose(a, b, atol=1e-4), \
        "o gate oceânico deveria começar neutro (tanh(0)=0 e FiLM zerado)"
    print("  gate oceânico neutro na inicialização")


def test_distributed_chunk_sampler_partitions_without_overlap():
    """Dois ranks recebem batches distintos e o mesmo número de passos."""
    from types import SimpleNamespace
    from oceanatmo.data_loader import ChunkBlockSampler
    dummy = SimpleNamespace(
        cfg=SimpleNamespace(data=SimpleNamespace(chunk_days=10)),
        catalog=SimpleNamespace(issues=list(range(80))))
    a = ChunkBlockSampler(dummy, batch_size=4, seed=3, rank=0, world_size=2)
    b = ChunkBlockSampler(dummy, batch_size=4, seed=3, rank=1, world_size=2)
    aa, bb = list(a), list(b)
    assert len(aa) == len(bb) == len(a) == len(b)
    assert set(sum(aa, [])).isdisjoint(set(sum(bb, [])))
    print(f"  {len(aa)} batches/rank, sem sobreposição")


def test_ema_context_restores_training_weights():
    from oceanatmo.checkpoint import ExponentialMovingAverage
    layer = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        layer.weight.fill_(1.0)
    ema = ExponentialMovingAverage(layer, 0.9)
    with torch.no_grad():
        layer.weight.fill_(2.0)
    with ema.average_parameters(layer):
        assert torch.equal(layer.weight, torch.ones_like(layer.weight))
    assert torch.equal(layer.weight, torch.full_like(layer.weight, 2.0))
    assert torch.equal(ema.shadow["weight"], torch.ones_like(layer.weight))
    print("  validação EMA restaura os pesos crus")


def test_groupnorm_accepts_non_multiple_width():
    from oceanatmo.model import norm
    layer = norm(10, 8)
    assert layer.num_groups == 5
    assert torch.isfinite(layer(torch.randn(2, 10, 3, 3))).all()
    print("  GroupNorm escolhe divisor válido")


def test_causal_ocean_rule():
    """A regra do ORAS5 é pelo fim do mês, nunca pelo timestamp do dia 15/16."""
    import calendar, datetime as dt
    from oceanatmo.data_loader import previous_complete_months
    for iso in ("2020-01-31", "2020-03-31", "2020-12-31", "2020-02-01", "1990-05-31"):
        issue = np.datetime64(iso)
        months = previous_complete_months(issue, 12, 0)
        assert len(months) == 12
        y, m = months[-1]
        end = dt.date(y, m, calendar.monthrange(y, m)[1])
        assert end < issue.astype("datetime64[D]").astype(dt.date), \
            f"vazamento em {iso}: mês {y}-{m:02d} termina em {end}"
    print("  nenhum mês ORAS5 termina em ou depois da emissão (inclui dia 31)")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in tests:
        print(f"\n=== {fn.__name__} ===")
        try:
            fn()
            print("  PASSOU")
        except Exception as exc:               # noqa: BLE001
            failed += 1
            import traceback
            traceback.print_exc()
            print("  FALHOU")
    print(f"\n{len(tests) - failed}/{len(tests)} testes passaram")
    raise SystemExit(1 if failed else 0)
