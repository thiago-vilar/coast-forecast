"""Baselines pareados às mesmas emissões, alvos e pesos da avaliação neural."""
import numpy as np
import torch
import torch.nn.functional as F
from config import RAIN_CLASS_BOUNDARIES_MM
from .losses import censor_rain_mm, rain_class_labels


def cutoff_calibration_years(cfg, train_years, eval_years, skip=False):
    """Validação histórica usa 0.5; p* reservado só é usado em anos posteriores."""
    if not eval_years:
        raise ValueError("período de avaliação vazio")
    lo, hi = cfg.split.calibration_years
    if skip or min(eval_years) <= hi:
        return []
    years = list(range(lo, hi + 1))
    if set(years) & set(train_years) or (train_years and max(train_years) >= lo):
        raise ValueError("calibração p* deve ser posterior e separada do treino")
    return years


class PersistenceDistribution:
    floor = 1

    def __init__(self, last_mm, n_leads):
        self.values = censor_rain_mm(last_mm)[:, None, None].expand(-1, n_leads, 1, -1, -1)

    def mean_mm(self):
        return self.values

    def exceedance(self, threshold):
        return (self.values >= threshold).float()

    def class_probabilities(self):
        labels = rain_class_labels(self.values[:, :, 0])
        return F.one_hot(labels.clamp(min=0), 6).permute(0, 1, 4, 2, 3).float()

    def quantile_samples(self, n, generator=None):
        return self.values.unsqueeze(0).expand(n, *self.values.shape)


class ClimatologyDistribution:
    """Frequências e média, sem inventar distribuição contínua para CRPS."""
    floor = 1

    def __init__(self, climatology, dates, leads, device):
        n = max(leads) + 1
        def tensor(array):
            return torch.as_tensor(array[:, list(leads)], device=device, dtype=torch.float32)
        self.mean = tensor(climatology.mean_mm(dates, n))
        self.valid = tensor(climatology.validity(dates, n))
        self.probs = {t: tensor(climatology.exceedance(dates, n, t)) for t in climatology.thresholds}

    def mean_mm(self):
        return self.mean

    def exceedance(self, threshold):
        return self.probs[threshold]

    def class_probabilities(self):
        exc = [self.probs[t] for t in RAIN_CLASS_BOUNDARIES_MM]
        return torch.cat([1-exc[0]] + [a-b for a,b in zip(exc, exc[1:])] + [exc[-1]], dim=2)


def skill_comparison(model, reference):
    def skill(m, r):
        return 1 - m / r if np.isfinite(m) and np.isfinite(r) and r > 0 else float("nan")
    return {
        "rpss": skill(model["rps"], reference["rps"]),
        "crpss": skill(model["crps"], reference["crps"]),
        "by_event": {key: {"bss": skill(entry["brier"], reference["grid"][key]["brier"]),
                           "delta_csi": entry["csi"] - reference["grid"][key]["csi"]}
                     for key, entry in model["grid"].items()},
        "note": "mesmas datas/celulas/pesos; IC por previsão no relatório, não IC da diferença de CSI",
    }
