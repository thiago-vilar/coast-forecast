"""Contrato de 1 mm, estabilidade numérica e validade dos escores."""
import numpy as np
import pytest
import torch
from config import Config, Paths, EXCEEDANCE_THRESHOLDS_MM
from oceanatmo.losses import RainDistribution, ForecastLoss, rain_class_labels
from oceanatmo.metrics import MetricAccumulator, crps_ensemble_map
from oceanatmo.verification import PersistenceDistribution


def batch(y, valid=None):
    return {"y_rain_mm": y, "target_valid": torch.ones_like(y) if valid is None else valid,
            "regional_weights": torch.ones(y.shape[0], *y.shape[-2:]),
            "regional_train_weights": torch.ones(y.shape[0], *y.shape[-2:]),
            "land_fraction": torch.ones(y.shape[0], *y.shape[-2:]),
            "rmr_weights": torch.ones(y.shape[0], *y.shape[-2:])}


def test_class_edges_do_not_round():
    y = torch.tensor([0., .99, 1., 9.99, 10., 19.99, 20., 49.99, 50., 99.99, 100., float('nan'), -1.])
    assert rain_class_labels(y).tolist() == [0,0,1,1,2,2,3,3,4,4,5,-1,-1]


@pytest.mark.parametrize("family", ["gamma", "lognormal"])
def test_probability_mass_samples_and_mean_agree(family):
    d = RainDistribution(torch.zeros(1, 1, 10, 1, 1), 3, family)
    probabilities = d.class_probabilities()
    assert torch.all(probabilities >= 0)
    assert torch.allclose(probabilities.sum(2), torch.ones(1,1,1,1), atol=1e-6)
    assert torch.equal(d.exceedance(1), d.p_wet)
    assert torch.allclose(d.full_cdf(0), 1-d.p_wet)
    a = d.quantile_samples(50000, torch.Generator().manual_seed(4))
    b = d.quantile_samples(50000, torch.Generator().manual_seed(4))
    assert torch.equal(a,b)
    assert torch.all((a == 0) | (a >= 1))
    assert abs(a.mean().item() - d.mean_mm().item()) < .025
    assert abs((a >= 1).float().mean().item() - d.exceedance(1).item()) < .012


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_loss_stable_under_low_precision_occurrence(dtype, tmp_path):
    cfg = Config("local", Paths(tmp_path, tmp_path, tmp_path))
    raw = torch.zeros(1, 9, 10, 2, 2, dtype=dtype)
    raw[:, :, 0] = 30
    raw.requires_grad_()
    y = torch.zeros(1, 9, 2, 2)
    y[..., 0, 0] = 1
    y[..., 0, 1] = 150
    loss, _ = ForecastLoss(cfg, EXCEEDANCE_THRESHOLDS_MM)(raw, batch(y))
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(raw.grad).all()


def test_all_invalid_has_zero_loss_zero_gradient_and_no_observations(tmp_path):
    cfg = Config("local", Paths(tmp_path,tmp_path,tmp_path))
    raw = torch.randn(1,9,10,3,3, requires_grad=True)
    y = torch.full((1,9,3,3), float("nan"))
    data = batch(y, torch.zeros_like(y))
    loss, parts = ForecastLoss(cfg, EXCEEDANCE_THRESHOLDS_MM)(raw, data)
    assert loss.item() == 0 and all(v == 0 for v in parts.values())
    loss.backward()
    assert torch.equal(raw.grad, torch.zeros_like(raw.grad))
    acc = MetricAccumulator(tuple(range(9)), EXCEEDANCE_THRESHOLDS_MM)
    acc.update(RainDistribution(raw.detach(),3), y, data['regional_weights'], valid=data['target_valid'])
    assert acc.summary()['n_valid'] == 0 and np.isnan(acc.summary()['crps'])


def test_crps_exact_pairs_matches_explicit_calculation():
    samples = torch.tensor([0., 1., 4.]).reshape(3,1,1,1,1,1)
    obs = torch.tensor(2.).reshape(1,1,1,1,1)
    brute = (samples-obs).abs().mean(0) - .5*(samples[:,None]-samples[None,:]).abs().mean((0,1))
    assert torch.allclose(crps_ensemble_map(samples,obs), brute)


def test_metrics_batch_partition_and_invalid_cell_invariance():
    y = torch.tensor([[[[2., 100.]]], [[[4., 9.]]], [[[10., 1.]]]])
    prediction = torch.tensor([[[1., 12.]], [[5., 8.]], [[8., 1.]]])
    valid = torch.ones_like(y)
    valid[0,0,0,1] = 0
    weights = torch.ones(3,1,2)
    a, b = [MetricAccumulator((0,), (1,10,20,50,100)) for _ in range(2)]
    a.update(PersistenceDistribution(prediction,1), y, weights, valid=valid, n_samples=1)
    for start,stop in ((0,2),(2,3)):
        b.update(PersistenceDistribution(prediction[start:stop],1), y[start:stop], weights[start:stop],
                 valid=valid[start:stop], n_samples=1)
    for key in ('mae_mm','rmse_mm','crps','rps','n_valid'):
        assert a.summary()[key] == pytest.approx(b.summary()[key])
    assert a.summary()['n_valid'] == 5


def test_no_sampler_does_not_report_zero_crps():
    acc = MetricAccumulator((0,), (1,10,20,50,100))
    d = PersistenceDistribution(torch.ones(1,1,1),1)
    acc.update(d, torch.ones(1,1,1,1), torch.ones(1,1,1), n_samples=0)
    assert np.isnan(acc.summary()['crps'])
