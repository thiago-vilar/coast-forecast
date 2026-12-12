"""Verificação meteorológica com máscaras, área e contrato de chuva explícitos.

MAE/RMSE comparam a média prevista ao acumulado BRUTO, inclusive chuvisco.
CRPS compara a distribuição censurada ao alvo censurado em <1 mm. Classes e
excedências sempre usam observações não arredondadas. Cada lead tem seu próprio
denominador válido; ausentes nunca são contados como dias secos.

CRPS usa todos os pares do ensemble via ordenação, sem permutação aleatória.
O acumulador soma numeradores/denominadores, e não médias de batches de tamanhos
diferentes. Os scores de skill precisam de referências com o mesmo contrato,
datas e máscaras; um score positivo isolado não representa 90% de acerto.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
import torch

from oceanatmo.losses import (
    RAIN_CLASS_LABELS, RAIN_CLASS_THRESHOLDS_MM, censor_rain_mm,
    effective_weights, neighborhood_fractions, ordinal_rps_map, rain_class_labels,
)


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator > 0 else float("nan")


def _sum_valid(value: torch.Tensor, w: torch.Tensor) -> float:
    return float((torch.where(w > 0, value, torch.zeros_like(value)) * w).sum())


def _observed_valid(obs: torch.Tensor, valid: torch.Tensor | None) -> torch.Tensor:
    ok = torch.isfinite(obs)
    if valid is not None:
        # Reutiliza a regra de broadcasting dos pesos para máscaras por lead.
        supplied = effective_weights(obs, torch.ones_like(obs), valid)
        ok = ok & (supplied > 0)
    return ok


@dataclass
class Contingency:
    hits: float = 0.0
    misses: float = 0.0
    false_alarms: float = 0.0
    correct_negatives: float = 0.0

    def __add__(self, other: "Contingency") -> "Contingency":
        return Contingency(self.hits + other.hits, self.misses + other.misses,
                           self.false_alarms + other.false_alarms,
                           self.correct_negatives + other.correct_negatives)

    @property
    def total(self):
        return self.hits + self.misses + self.false_alarms + self.correct_negatives

    @property
    def pod(self):
        return _ratio(self.hits, self.hits + self.misses)

    @property
    def far(self):
        return _ratio(self.false_alarms, self.hits + self.false_alarms)

    @property
    def csi(self):
        return _ratio(self.hits, self.hits + self.misses + self.false_alarms)

    @property
    def frequency_bias(self):
        return _ratio(self.hits + self.false_alarms, self.hits + self.misses)

    @property
    def ets(self):
        if self.total <= 0:
            return float("nan")
        ref = (self.hits + self.misses) * (self.hits + self.false_alarms) / self.total
        den = self.hits + self.misses + self.false_alarms - ref
        return (self.hits - ref) / den if den != 0 else float("nan")

    @property
    def accuracy(self):
        return _ratio(self.hits + self.correct_negatives, self.total)

    @property
    def base_rate(self):
        return _ratio(self.hits + self.misses, self.total)

    def as_dict(self):
        return {
            "hits": self.hits, "misses": self.misses, "false_alarms": self.false_alarms,
            "correct_negatives": self.correct_negatives, "pod": self.pod, "far": self.far,
            "csi": self.csi, "ets": self.ets, "frequency_bias": self.frequency_bias,
            "accuracy": self.accuracy, "base_rate": self.base_rate,
            "always_dry_accuracy": 1.0 - self.base_rate,
        }


def contingency(pred_event: torch.Tensor, obs_event: torch.Tensor,
                weights: torch.Tensor, valid: torch.Tensor | None = None) -> Contingency:
    """Contagens ponderadas; passe valid antes de converter ausentes para bool."""
    if pred_event.ndim == 5 and obs_event.ndim == 4:
        obs_event = obs_event.unsqueeze(2)
    if pred_event.shape != obs_event.shape:
        raise ValueError("previsão e observação devem ter a mesma forma, sem broadcasting implícito")
    ok = _observed_valid(obs_event, valid)
    w = effective_weights(pred_event, weights, ok)
    p = torch.where(w > 0, pred_event.float(), 0)
    o = torch.where(w > 0, obs_event.float(), 0)
    return Contingency(float((p * o * w).sum()), float(((1 - p) * o * w).sum()),
                       float((p * (1 - o) * w).sum()), float(((1 - p) * (1 - o) * w).sum()))


def brier_score(prob: torch.Tensor, obs_event: torch.Tensor, weights: torch.Tensor,
                valid: torch.Tensor | None = None) -> float:
    w = effective_weights(prob, weights, _observed_valid(obs_event, valid))
    return _ratio(_sum_valid((prob - obs_event.float()).square(), w), float(w.sum()))


def brier_skill_score(bs_model: float, bs_reference: float) -> float:
    return 1.0 - bs_model / bs_reference if bs_reference > 0 else float("nan")


def crps_skill_score(crps_model: float, crps_reference: float) -> float:
    return 1.0 - crps_model / crps_reference if crps_reference > 0 else float("nan")


def crps_ensemble_map(samples: torch.Tensor, obs: torch.Tensor,
                      fair: bool = False) -> torch.Tensor:
    """CRPS por observação usando todos os pares em O(n log n), sem RNG.

    Padrão: CRPS exato da distribuição empírica do ensemble (denominador n²).
    fair=True: estimador não enviesado do CRPS de uma distribuição subjacente,
    para amostras IID (denominador n(n-1)); pode ser negativo por erro amostral.
    Um ensemble de um membro reduz ao erro absoluto.
    """
    n = samples.shape[0]
    if n < 1:
        raise ValueError("ensemble vazio")
    samples, obs = samples.float(), obs.float()
    first = (samples - obs.unsqueeze(0)).abs().mean(0)
    if n == 1:
        return first
    ordered = samples.sort(dim=0).values
    coefficients = (2 * torch.arange(1, n + 1, device=samples.device) - n - 1)
    coefficients = coefficients.reshape(n, *([1] * (samples.ndim - 1)))
    denominator = n * (n - 1) if fair else n * n
    half_pairwise = (ordered * coefficients).sum(0) / denominator
    return first - half_pairwise


def crps_ensemble(samples: torch.Tensor, obs: torch.Tensor, weights: torch.Tensor,
                  valid: torch.Tensor | None = None, fair: bool = False) -> float:
    w = effective_weights(obs, weights, _observed_valid(obs, valid))
    score = crps_ensemble_map(samples, obs, fair)
    return _ratio(_sum_valid(score, w), float(w.sum()))


def ranked_probability_score(class_probs: torch.Tensor, obs_mm: torch.Tensor,
                             weights: torch.Tensor, valid: torch.Tensor | None = None) -> float:
    if obs_mm.ndim == 4:
        obs_mm = obs_mm.unsqueeze(2)
    ok = _observed_valid(obs_mm, valid) & (obs_mm >= 0)
    w = effective_weights(obs_mm, weights, ok)
    return _ratio(_sum_valid(ordinal_rps_map(class_probs, obs_mm), w), float(w.sum()))


def reliability_bins(prob: torch.Tensor, obs_event: torch.Tensor, weights: torch.Tensor,
                     n_bins: int = 10, valid: torch.Tensor | None = None) -> dict:
    """Curva ponderada, com somas publicadas para agregação exata entre batches."""
    w = effective_weights(prob, weights, _observed_valid(obs_event, valid))
    edges = np.linspace(0, 1, n_bins + 1)
    p, o, ww = (x.detach().cpu().numpy().reshape(-1) for x in (prob, obs_event.float(), w))
    out = {key: [] for key in ("bin_center", "forecast_mean", "observed_freq", "weight",
                               "forecast_sum", "observed_sum")}
    for k in range(n_bins):
        selected = ((p >= edges[k]) & (p < edges[k + 1] if k < n_bins - 1 else p <= 1))
        selected &= ww > 0
        wt = float(ww[selected].sum())
        ps, os = float((p[selected] * ww[selected]).sum()), float((o[selected] * ww[selected]).sum())
        for key, value in (("bin_center", (edges[k] + edges[k + 1]) / 2),
                           ("weight", wt), ("forecast_sum", ps), ("observed_sum", os),
                           ("forecast_mean", _ratio(ps, wt)), ("observed_freq", _ratio(os, wt))):
            out[key].append(float(value))
    return out


def fractions_skill_score(prob: torch.Tensor, obs_event: torch.Tensor, window: int,
                          weights: torch.Tensor | None = None,
                          valid: torch.Tensor | None = None) -> float:
    """FSS ponderado. Para o FSS categórico, passe a previsão binária de evento.

    Se a entrada for uma probabilidade, o resultado é a versão probabilística
    da fração. Bordas e vizinhos ausentes são excluídos do suporte local.
    """
    weights = torch.ones_like(prob) if weights is None else weights
    ok = _observed_valid(obs_event, valid)
    pf, po, w = neighborhood_fractions(prob, obs_event.float(), weights, ok, window)
    numerator = float(((pf - po).square() * w).sum())
    denominator = float(((pf.square() + po.square()) * w).sum())
    return 1.0 - numerator / denominator if denominator > 0 else float("nan")


def _class_summary(matrix: np.ndarray) -> dict:
    support, predicted = matrix.sum(axis=1), matrix.sum(axis=0)
    hit = np.diag(matrix)
    precision = np.divide(hit, predicted, out=np.full(6, np.nan), where=predicted > 0)
    recall = np.divide(hit, support, out=np.full(6, np.nan), where=support > 0)
    f1 = np.divide(2 * hit, support + predicted, out=np.full(6, np.nan),
                   where=(support + predicted) > 0)

    def finite_mean(x):
        return float(np.mean(x[np.isfinite(x)])) if np.isfinite(x).any() else float("nan")

    return {
        "labels_mm_24h": list(RAIN_CLASS_LABELS), "confusion_rows_observed_columns_predicted": matrix.tolist(),
        "support_weight": support.tolist(), "precision": precision.tolist(), "recall": recall.tolist(),
        "f1": f1.tolist(), "macro_f1_present_classes": finite_mean(f1),
        "balanced_accuracy_observed_classes": finite_mean(recall),
        "accuracy": _ratio(float(hit.sum()), float(matrix.sum())),
        "always_dry_accuracy": _ratio(float(support[0]), float(matrix.sum())),
    }


class ProbabilityCutoffScanner:
    """Escolhe p* somente em um período de calibração separado do teste."""

    def __init__(self, candidates=None):
        self.candidates = tuple(float(x) for x in
                                (np.linspace(0.05, 0.95, 19) if candidates is None else candidates))
        if not self.candidates or any(not 0 < x < 1 for x in self.candidates):
            raise ValueError("candidatos de p* devem estar estritamente entre 0 e 1")
        self.tables = {p: Contingency() for p in self.candidates}

    @torch.no_grad()
    def update(self, probability: torch.Tensor, observed: torch.Tensor,
               weights: torch.Tensor, valid: torch.Tensor | None = None) -> None:
        if probability.ndim == 5 and observed.ndim == 4:
            observed = observed.unsqueeze(2)
        if probability.shape != observed.shape:
            raise ValueError("p*: probabilidade e observação têm formas incompatíveis")
        support = effective_weights(probability, weights, _observed_valid(observed, valid)) > 0
        values = probability[support]
        if not torch.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise ValueError("p*: probabilidade inválida em observação válida")
        for p in self.candidates:
            self.tables[p] = self.tables[p] + contingency(probability >= p, observed,
                                                           weights, valid)

    def best(self) -> float:
        if not any(table.total > 0 for table in self.tables.values()):
            raise ValueError("p*: nenhuma observação válida na calibração")
        scores = {p: table.csi for p, table in self.tables.items()}
        finite = [(score, p) for p, score in scores.items() if np.isfinite(score)]
        if not finite:
            return 0.5
        # Empates ficam no candidato mais próximo do corte convencional.
        return max(finite, key=lambda item: (item[0], -abs(item[1] - 0.5)))[1]


def scan_probability_cutoff(probability: torch.Tensor, observed: torch.Tensor,
                           weights: torch.Tensor, valid: torch.Tensor | None = None,
                           candidates=None) -> float:
    scanner = ProbabilityCutoffScanner(candidates)
    scanner.update(probability, observed, weights, valid)
    return scanner.best()


@dataclass
class MetricAccumulator:
    """Relatórios por lead e limiar; mantém a interface histórica update/summary."""
    leads: tuple[int, ...]
    thresholds: tuple[float, ...]
    decision_threshold: float = 0.5
    fss_windows: tuple[int, ...] = (1, 3, 5)
    reliability_n_bins: int = 10
    sample_seed: int = 0
    tables: dict = field(default_factory=dict)
    brier_num: dict = field(default_factory=dict)
    brier_den: dict = field(default_factory=dict)
    lead_totals: dict = field(default_factory=dict)
    fss_totals: dict = field(default_factory=dict)
    reliability_totals: dict = field(default_factory=dict)
    class_confusions: dict = field(default_factory=dict)
    sample_sizes: set = field(default_factory=set)
    issue_contingencies: dict = field(default_factory=dict, repr=False)
    _generators: dict = field(default_factory=dict, repr=False)

    @torch.no_grad()
    def update(self, dist, y: torch.Tensor, weights: torch.Tensor,
               n_samples: int = 24, valid: torch.Tensor | None = None,
               issue_dates=None) -> None:
        """y [B,L,1,H,W] bruto; valid também aceita [B,L,H,W].

        Uma previsão não finita em alvo válido falha explicitamente, em vez de
        melhorar métricas descartando silenciosamente os erros do modelo.
        """
        if y.ndim == 4:
            y = y.unsqueeze(2)
        if y.shape[1] != len(self.leads):
            raise ValueError("número de leads do alvo diverge do acumulador")
        if issue_dates is not None and len(issue_dates) != y.shape[0]:
            raise ValueError("issue_dates deve ter uma data por emissão do batch")
        ok = _observed_valid(y, valid) & (y >= 0)
        w = effective_weights(y, weights, ok)
        support = w > 0
        safe_y = torch.where(support, y.float(), torch.zeros_like(y.float()))
        y_censored = censor_rain_mm(safe_y, dist.floor)
        mean = dist.mean_mm()
        class_probs = dist.class_probabilities()
        if not torch.isfinite(mean[support]).all():
            raise ValueError("média prevista não finita em alvo válido")
        if not torch.isfinite(class_probs[support.expand_as(class_probs)]).all():
            raise ValueError("probabilidade prevista não finita em alvo válido")
        predictions = {tau: dist.exceedance(tau) for tau in self.thresholds}
        device_key = str(y.device)
        if device_key not in self._generators:
            self._generators[device_key] = torch.Generator(device=y.device).manual_seed(self.sample_seed)
        if n_samples < 0:
            raise ValueError("n_samples deve ser >= 0; zero desabilita apenas CRPS")
        crps_map = torch.zeros_like(safe_y)
        if n_samples:
            samples = dist.quantile_samples(n_samples, generator=self._generators[device_key])
            if not torch.isfinite(samples[support.unsqueeze(0).expand_as(samples)]).all():
                raise ValueError("amostra prevista não finita em alvo válido")
            samples = torch.where(support.unsqueeze(0), samples, torch.zeros_like(samples))
            crps_map = crps_ensemble_map(samples, y_censored)
        rps_map = ordinal_rps_map(class_probs, safe_y)
        class_true, class_pred = rain_class_labels(safe_y), class_probs.argmax(2, keepdim=True)
        self.sample_sizes.add(n_samples)

        for li, lead in enumerate(self.leads):
            wl, yl = w[:, li:li + 1], safe_y[:, li:li + 1]
            den = float(wl.sum())
            sums = self.lead_totals.setdefault(lead, {"weight": 0.0, "mae": 0.0, "mse": 0.0,
                                                     "crps": 0.0, "crps_weight": 0.0,
                                                     "rps": 0.0, "n_valid": 0})
            sums["weight"] += den
            sums["n_valid"] += int((wl > 0).sum())
            error = mean[:, li:li + 1] - yl
            sums["mae"] += _sum_valid(error.abs(), wl)
            sums["mse"] += _sum_valid(error.square(), wl)
            sums["crps"] += _sum_valid(crps_map[:, li:li + 1], wl)
            sums["crps_weight"] += den if n_samples else 0
            sums["rps"] += _sum_valid(rps_map[:, li:li + 1], wl)
            actual = class_true[:, li:li + 1]
            predicted = class_pred[:, li:li + 1]
            selection = wl > 0
            bins = (actual[selection] * 6 + predicted[selection]).long()
            matrix = torch.bincount(bins, weights=wl[selection], minlength=36).reshape(6, 6)
            self.class_confusions[lead] = self.class_confusions.get(lead, np.zeros((6, 6))) + matrix.cpu().numpy()

            for tau in self.thresholds:
                prob = predictions[tau][:, li:li + 1]
                obs = yl >= tau
                event = prob >= self.decision_threshold
                key = (lead, tau)
                batch_table = contingency(event, obs, wl)
                self.tables[key] = self.tables.get(key, Contingency()) + batch_table
                if issue_dates is not None:
                    daily = self.issue_contingencies.setdefault(key, {})
                    for bi, date in enumerate(issue_dates):
                        day_table = contingency(event[bi:bi + 1], obs[bi:bi + 1],
                                                wl[bi:bi + 1])
                        day = str(date)[:10]
                        daily[day] = daily.get(day, Contingency()) + day_table
                self.brier_num[key] = self.brier_num.get(key, 0.0) + _sum_valid((prob - obs.float()).square(), wl)
                self.brier_den[key] = self.brier_den.get(key, 0.0) + den
                for window in self.fss_windows:
                    pf, po, wf = neighborhood_fractions(event.float(), obs.float(), wl, None, window)
                    fkey = (lead, tau, window)
                    totals = self.fss_totals.setdefault(fkey, [0.0, 0.0])
                    totals[0] += float(((pf - po).square() * wf).sum())
                    totals[1] += float(((pf.square() + po.square()) * wf).sum())
                hist = reliability_bins(prob, obs, wl, self.reliability_n_bins)
                rt = self.reliability_totals.setdefault(key, np.zeros((3, self.reliability_n_bins)))
                rt += np.asarray([hist["weight"], hist["forecast_sum"], hist["observed_sum"]])

    def summary(self) -> dict:
        grid, per_lead = {}, {}
        for (lead, tau), table in sorted(self.tables.items()):
            entry = table.as_dict()
            entry["brier"] = _ratio(self.brier_num[(lead, tau)], self.brier_den[(lead, tau)])
            daily = self.issue_contingencies.get((lead, tau), {})
            if daily:
                ordered = [daily[key] for key in sorted(daily)]
                numerators = np.asarray([x.hits for x in ordered], dtype=float)
                denominators = np.asarray([x.hits + x.misses + x.false_alarms
                                           for x in ordered], dtype=float)
                lo, hi = block_bootstrap_ci(
                    numerators, block_days=30, n_boot=1000,
                    seed=self.sample_seed + lead * 1000 + int(tau * 10),
                    denominators=denominators, issue_dates=sorted(daily))
                entry["csi_ci95"] = [lo, hi]
                entry["csi_ci_method"] = "block_bootstrap_ratio_of_sums_30d"
                entry["issue_contingencies"] = {
                    "dates": sorted(daily),
                    **{name: [getattr(x, name) for x in ordered] for name in
                       ("hits", "misses", "false_alarms", "correct_negatives")},
                }
                entry["csi_ci_n_issues"] = len(ordered)
            else:
                entry["csi_ci95"] = [float("nan"), float("nan")]
            entry["fss"] = {}
            for window in self.fss_windows:
                num, den = self.fss_totals[(lead, tau, window)]
                entry["fss"][str(window)] = 1 - num / den if den > 0 else float("nan")
            ww, ps, os = self.reliability_totals[(lead, tau)]
            entry["reliability"] = {
                "bin_center": ((np.arange(self.reliability_n_bins) + 0.5) / self.reliability_n_bins).tolist(),
                "weight": ww.tolist(), "forecast_mean": [_ratio(float(p), float(w)) for p, w in zip(ps, ww)],
                "observed_freq": [_ratio(float(o), float(w)) for o, w in zip(os, ww)],
            }
            grid[f"D+{lead}|>={tau:g}mm"] = entry
        aggregate = {k: 0.0 for k in ("weight", "mae", "mse", "crps", "crps_weight", "rps", "n_valid")}
        for lead, totals in sorted(self.lead_totals.items()):
            for key in aggregate:
                aggregate[key] += totals[key]
            den = totals["weight"]
            per_lead[f"D+{lead}"] = {
                "mae_mm": _ratio(totals["mae"], den), "rmse_mm": math.sqrt(_ratio(totals["mse"], den)),
                "crps": _ratio(totals["crps"], totals["crps_weight"]), "rps": _ratio(totals["rps"], den),
                "valid_weight": den, "n_valid": totals["n_valid"],
                "classification": _class_summary(self.class_confusions[lead]),
            }
        den = aggregate["weight"]
        return {
            "grid": grid, "per_lead": per_lead,
            "mae_mm": _ratio(aggregate["mae"], den), "rmse_mm": math.sqrt(_ratio(aggregate["mse"], den)),
            "crps": _ratio(aggregate["crps"], aggregate["crps_weight"]), "rps": _ratio(aggregate["rps"], den),
            "valid_weight": den, "n_valid": int(aggregate["n_valid"]),
            "verification_contract": {
                "quantity_target": "raw_mm_without_rounding",
                "probabilistic_target": "censored_below_distribution_floor",
                "class_thresholds_mm": list(RAIN_CLASS_THRESHOLDS_MM),
                "crps_estimator": "exact_all_pairs_empirical_ensemble",
                "crps_ensemble_sizes": sorted(self.sample_sizes),
                "crps_sampling_seed": self.sample_seed,
                "event_probability_cutoff": self.decision_threshold,
                "fss_forecast": "binary_event_at_probability_cutoff",
                "rps_normalization": "mean_over_five_cumulative_class_boundaries",
            },
        }


def block_bootstrap_ci(values: np.ndarray, block_days: int = 30, n_boot: int = 1000,
                       alpha: float = 0.05, seed: int = 0,
                       denominators: np.ndarray | None = None,
                       issue_dates=None) -> tuple[float, float]:
    """IC por blocos; opcionalmente calcula uma razão de somas (CSI)."""
    if denominators is not None:
        return block_bootstrap_ratio_ci(values, denominators, block_days, n_boot, alpha, seed,
                                        issue_dates=issue_dates)
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or block_days < 1 or n_boot < 1 or not 0 < alpha < 1:
        raise ValueError("valores 1-D e parâmetros de bootstrap válidos são obrigatórios")
    n = len(values)
    if n < block_days * 2 or not np.isfinite(values).any():
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(n / block_days)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, n - block_days + 1, size=n_blocks)
        sample = np.concatenate([values[s:s + block_days] for s in starts])[:n]
        finite = sample[np.isfinite(sample)]
        stats[b] = finite.mean() if len(finite) else np.nan
    finite_stats = stats[np.isfinite(stats)]
    if not len(finite_stats):
        return float("nan"), float("nan")
    return tuple(float(v) for v in np.quantile(finite_stats, [alpha / 2, 1 - alpha / 2]))


def block_bootstrap_ratio_ci(numerators: np.ndarray, denominators: np.ndarray,
                             block_days: int = 30, n_boot: int = 1000,
                             alpha: float = 0.05, seed: int = 0,
                             issue_dates=None) -> tuple[float, float]:
    """IC da razão de somas; blocos não atravessam lacunas nas datas fornecidas."""
    numerators = np.asarray(numerators, dtype=float)
    denominators = np.asarray(denominators, dtype=float)
    if (numerators.ndim != 1 or denominators.shape != numerators.shape
            or block_days < 1 or n_boot < 1 or not 0 < alpha < 1
            or not np.isfinite(numerators).all() or not np.isfinite(denominators).all()
            or (denominators < 0).any()):
        raise ValueError("numeradores/denominadores e parâmetros de bootstrap inválidos")
    n = len(numerators)
    dates = None if issue_dates is None else np.asarray(issue_dates, dtype="datetime64[D]")
    if dates is not None and (dates.shape != (n,) or np.isnat(dates).any()
                              or (np.diff(dates).astype(int) <= 0).any()):
        raise ValueError("datas do bootstrap devem ser únicas, ordenadas e pareadas às contagens")
    if n < block_days * 2:
        return float("nan"), float("nan")
    starts = np.arange(n - block_days + 1)
    if dates is not None:
        starts = starts[(dates[starts + block_days - 1] - dates[starts]).astype(int)
                        == block_days - 1]
    if not len(starts) or starts[-1] - starts[0] < block_days:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(n / block_days)
    chosen = rng.choice(starts, size=(n_boot, n_blocks))
    lengths = np.full(n_blocks, block_days)
    lengths[-1] = n - (n_blocks - 1) * block_days
    def resampled_sums(values):
        prefix = np.r_[0., np.cumsum(values)]
        return (prefix[chosen + lengths] - prefix[chosen]).sum(axis=1)
    num, den = resampled_sums(numerators), resampled_sums(denominators)
    stats = np.divide(num, den, out=np.full(n_boot, np.nan), where=den > 0)
    finite = stats[np.isfinite(stats)]
    if not len(finite):
        return float("nan"), float("nan")
    return tuple(float(v) for v in np.quantile(finite, [alpha / 2, 1 - alpha / 2]))
