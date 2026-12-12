"""Contrato probabilístico shifted_hurdle_v2 e perdas de chuva.

O produto probabilístico censura acumulados menores que 1 mm para zero. No ramo
molhado, Y = 1 + Z, com Z uma mistura Gamma (ou lognormal). Portanto ocorrência,
densidade, classes, média e amostras descrevem a MESMA distribuição. Isto é uma
mistura deslocada, não uma Gamma truncada.

As seis classes usam o acumulado original, sem arredondamento:
<1, [1,10), [10,20), [20,50), [50,100), >=100 mm/24h. Elas são derivadas da CDF.

A NLL tem gradiente completo nos parâmetros da Gamma. A CDF Gamma usa
gammainc(shape.detach(), ...): PyTorch não implementa a derivada no primeiro
argumento. BCE/RPS/FSS auxiliares diferenciam pesos, ocorrência e escala, mas
não shape; a alternativa lognormal diferencia todos. As perdas são calculadas
em FP32, fora de autocast, inclusive quando o encoder usa AMP.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

_EPS = 1e-6
_SQRT2 = math.sqrt(2.0)
RAIN_CONTRACT_VERSION = "shifted_hurdle_v2"
RAIN_CLASS_THRESHOLDS_MM = (1.0, 10.0, 20.0, 50.0, 100.0)
RAIN_CLASS_LABELS = ("<1", "1-<10", "10-<20", "20-<50", "50-<100", ">=100")


def censor_rain_mm(y: torch.Tensor, floor_mm: float = 1.0) -> torch.Tensor:
    """Alvo da distribuição: mantém >= piso e representa chuvisco por zero.

    NaN/Inf continuam inválidos; a validade é tratada separadamente nas perdas
    e métricas. Não substitui o rótulo físico bruto.
    """
    return torch.where(torch.isfinite(y) & (y < floor_mm), torch.zeros_like(y), y)


def rain_class_labels(y: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
    """Classes 0..5; -1 para ausentes/negativos. Não arredonda mm.

    Igualdade pertence à classe superior: exatamente 1, 10, 20, 50 e 100 mm
    recebem respectivamente as classes 1, 2, 3, 4 e 5.
    """
    ok = torch.isfinite(y) & (y >= 0)
    if valid is not None:
        ok = ok & torch.isfinite(valid) & (valid > 0)
    edges = y.new_tensor(RAIN_CLASS_THRESHOLDS_MM)
    labels = torch.bucketize(y.contiguous(), edges, right=True)
    return torch.where(ok, labels, torch.full_like(labels, -1))


def _expand_like(value: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Expande [H,W], [B,H,W], [B,L,H,W] ou [B,L,1,H,W]."""
    value = value.to(device=x.device)
    if x.dim() == 5:
        if value.dim() == 2:
            value = value[None, None, None]
        elif value.dim() == 3:
            value = value[:, None, None]
        elif value.dim() == 4:
            value = value.unsqueeze(2)
    return torch.broadcast_to(value, x.shape)


def effective_weights(x: torch.Tensor, weights: torch.Tensor,
                      valid: torch.Tensor | None = None) -> torch.Tensor:
    """Pesos válidos expandidos sobre batch/leads, sem renormalização implícita."""
    w = _expand_like(weights.float(), x)
    ok = torch.isfinite(w) & (w > 0)
    if valid is not None:
        v = _expand_like(valid, x)
        ok = ok & torch.isfinite(v) & (v > 0)
    return torch.where(ok, w, torch.zeros_like(w))


def weighted_mean(x: torch.Tensor, weights: torch.Tensor,
                  valid: torch.Tensor | None = None) -> torch.Tensor:
    """Média pelo peso realmente observado; ausentes saem do denominador.

    Um mapa inteiramente inválido devolve zero diferenciável, não NaN.
    Não finitos em posições com peso positivo permanecem explícitos.
    """
    w = effective_weights(x, weights, valid)
    safe_x = torch.where(w > 0, x, torch.zeros_like(x))
    return (safe_x * w).sum() / w.sum().clamp(min=_EPS)


class RainDistribution:
    """Chuva censurada, parametrizada por [B,L,1+3K,H,W].

    floor_mm é configurável por compatibilidade; o contrato atual usa 1 mm.
    Checkpoints da versão anterior não são semanticamente intercambiáveis.
    """

    contract_version = RAIN_CONTRACT_VERSION

    def __init__(self, raw: torch.Tensor, components: int, family: str = "gamma",
                 floor_mm: float = 1.0):
        if family not in ("gamma", "lognormal"):
            raise ValueError(f"Família desconhecida: {family!r}")
        if components < 1 or raw.ndim != 5 or raw.shape[2] != 1 + 3 * components:
            raise ValueError("raw deve ter forma [B,L,1+3K,H,W], com K >= 1")
        if not math.isfinite(floor_mm) or floor_mm <= 0:
            raise ValueError("floor_mm deve ser positivo e finito")
        self.components, self.family, self.floor = components, family, float(floor_mm)
        with torch.autocast(device_type=raw.device.type, enabled=False):
            raw = raw.float()
            self.logit_wet = raw[:, :, :1]
            rest, k = raw[:, :, 1:], components
            self.p_wet = torch.sigmoid(self.logit_wet)
            self.log_w = F.log_softmax(rest[:, :, :k], dim=2)
            self.a = F.softplus(rest[:, :, k:2 * k]) + _EPS
            self.b = F.softplus(rest[:, :, 2 * k:3 * k]) + _EPS
            if self.family == "lognormal":
                self.b = self.b.clamp(max=5.0)  # sigma limitado evita overflow de E[Y]

    def _log_prob_components(self, y: torch.Tensor) -> torch.Tensor:
        """log f_Z(y-piso). Na borda exata usa epsilon, apenas na densidade.

        A Gamma pode ter densidade infinita em Z=0. Uma observação exatamente
        no piso é molhada, avaliada em Z=1e-6 mm; não altera classes ou rótulos.
        """
        with torch.autocast(device_type=self.a.device.type, enabled=False):
            z = (y.float() - self.floor).clamp(min=_EPS)
            if self.family == "gamma":
                return ((self.a - 1) * z.log() - z / self.b
                        - self.a * self.b.log() - torch.lgamma(self.a))
            mu, sigma = self.a.log(), self.b
            return (-z.log() - sigma.log() - 0.5 * math.log(2 * math.pi)
                    - (z.log() - mu).square() / (2 * sigma.square()))

    def log_prob_positive(self, y: torch.Tensor) -> torch.Tensor:
        log_density = torch.logsumexp(self.log_w + self._log_prob_components(y),
                                      dim=2, keepdim=True)
        return torch.where(y >= self.floor, log_density,
                           torch.full_like(log_density, -torch.inf))

    def cdf(self, threshold: float | torch.Tensor) -> torch.Tensor:
        """CDF condicional do ramo molhado deslocado: F_+(tau), não a CDF total."""
        with torch.autocast(device_type=self.a.device.type, enabled=False):
            tau = torch.as_tensor(threshold, dtype=torch.float32, device=self.a.device)
            # O epsilon da densidade NÃO altera a CDF perto da borda.
            z = (tau - self.floor).clamp(min=torch.finfo(torch.float32).tiny)
            if self.family == "gamma":
                comp = torch.special.gammainc(self.a.detach(), z / self.b)
            else:
                comp = 0.5 * (1 + torch.erf((z.log() - self.a.log()) / (self.b * _SQRT2)))
            result = (self.log_w.exp() * comp).sum(dim=2, keepdim=True).clamp(0, 1)
            return torch.where(tau <= self.floor, torch.zeros_like(result), result)

    def full_cdf(self, threshold: float | torch.Tensor) -> torch.Tensor:
        """P(Yc <= tau), incluindo o átomo seco em zero e o intervalo (0,piso)."""
        tau = torch.as_tensor(threshold, dtype=torch.float32, device=self.a.device)
        result = 1 - self.p_wet + self.p_wet * self.cdf(tau)
        return torch.where(tau < 0, torch.zeros_like(result), result).clamp(0, 1)

    def exceedance(self, threshold: float) -> torch.Tensor:
        """P(Yc >= tau). Para 0 < tau <= piso, é exatamente p_wet."""
        if threshold <= 0:
            return torch.ones_like(self.p_wet)
        if threshold <= self.floor:
            return self.p_wet
        return (self.p_wet * (1 - self.cdf(threshold))).clamp(0, 1)

    def class_probabilities(self) -> torch.Tensor:
        """Probabilidades [B,L,6,H,W], derivadas de diferenças da CDF."""
        exceed = [self.exceedance(t) for t in RAIN_CLASS_THRESHOLDS_MM]
        probs = [1 - exceed[0]] + [a - b for a, b in zip(exceed, exceed[1:])] + [exceed[-1]]
        return torch.cat(probs, dim=2)

    def mean_mm(self) -> torch.Tensor:
        """Média da chuva CENSURADA: p_wet * (piso + E[Z])."""
        with torch.autocast(device_type=self.a.device.type, enabled=False):
            comp_mean = (self.a * self.b if self.family == "gamma"
                         else torch.exp(self.a.log() + 0.5 * self.b.square()))
            return self.p_wet * (self.floor + (self.log_w.exp() * comp_mean).sum(2, keepdim=True))

    def quantile_samples(self, n: int = 32, generator=None) -> torch.Tensor:
        """Amostras [n,B,L,1,H,W], sem gradiente, com RNG controlável.

        O nome histórico é preservado; são amostras, não uma grade de quantis.
        A mesma generator controla ocorrência, componente e magnitude.
        """
        if n < 1:
            raise ValueError("n deve ser >= 1")
        with torch.no_grad(), torch.autocast(device_type=self.a.device.type, enabled=False):
            shape = (n,) + tuple(self.p_wet.shape)
            rand_kw = {"device": self.a.device, "dtype": torch.float32, "generator": generator}
            wet = torch.rand(shape, **rand_kw) < self.p_wet.unsqueeze(0)
            cum = self.log_w.exp().cumsum(dim=2).unsqueeze(0)
            u = torch.rand(shape, **rand_kw)
            idx = (u > cum).sum(dim=3, keepdim=True).clamp(max=self.components - 1)
            expand = (n,) + tuple(self.a.shape)
            a = torch.gather(self.a.unsqueeze(0).expand(expand), 3, idx)
            b = torch.gather(self.b.unsqueeze(0).expand(expand), 3, idx)
            z = (torch._standard_gamma(a, generator=generator) * b if self.family == "gamma"
                 else torch.exp(a.log() + b * torch.randn(b.shape, **rand_kw)))
            return torch.where(wet, self.floor + z, torch.zeros_like(z))


def ordinal_rps_map(class_probs: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """RPS normalizado pelas cinco fronteiras, em [B,L,1,H,W]."""
    observed_class = rain_class_labels(y)
    edges = torch.arange(class_probs.shape[2] - 1, device=y.device).view(1, 1, -1, 1, 1)
    observed_cdf = (observed_class <= edges).float()
    return (class_probs.cumsum(2)[:, :, :-1] - observed_cdf).square().mean(2, keepdim=True)


def neighborhood_fractions(pred: torch.Tensor, obs: torch.Tensor, weights: torch.Tensor,
                           valid: torch.Tensor | None, window: int):
    """Frações locais sobre células válidas, inclusive nas bordas do domínio."""
    if window < 1 or window % 2 == 0:
        raise ValueError("window deve ser ímpar e positivo")
    w = effective_weights(pred, weights, valid)
    pred = torch.where(w > 0, pred, torch.zeros_like(pred))
    obs = torch.where(w > 0, obs, torch.zeros_like(obs))
    shape = pred.shape

    def pool(x):
        return F.avg_pool2d(x.reshape(-1, 1, *shape[-2:]), window, 1,
                            window // 2).reshape(shape)

    local_w = pool(w)
    pf = pool(pred * w) / local_w.clamp(min=_EPS)
    po = pool(obs * w) / local_w.clamp(min=_EPS)
    return pf, po, w


class ForecastLoss(nn.Module):
    """NLL + BCE de excedência + FSS suave + gradiente; RPS auxiliar opcional.

    NLL/BCE/RPS: regional em todas as células válidas + lambda_land em terra +
    lambda_rmr na RMR. regional_train_weights é a área da bbox inteira; batches
    antigos usam peso uniforme. regional_weights é reservado à avaliação
    terrestre. FSS/gradiente usam a componente regional válida.
    """

    def __init__(self, cfg, thresholds: tuple[float, ...]):
        super().__init__()
        self.cfg, self.thresholds, self.floor = cfg, thresholds, cfg_floor(cfg)
        t = cfg.train
        self.w_nll, self.w_exc = t.w_nll, t.w_exceedance
        self.w_fss, self.w_grad = t.w_soft_fss, t.w_gradient
        self.w_rps = getattr(t, "w_rps", 0.0)
        self.lambda_land, self.lambda_rmr = t.lambda_land, t.lambda_rmr

    def nll(self, dist: RainDistribution, y: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=y.device.type, enabled=False):
            y = y.float()
            positive_y = torch.where(y >= self.floor, y, torch.full_like(y, self.floor + 1))
            log_wet = -F.softplus(-dist.logit_wet) + dist.log_prob_positive(positive_y)
            log_dry = -F.softplus(dist.logit_wet)
            return -torch.where(y >= self.floor, log_wet, log_dry)

    def exceedance_bce(self, dist: RainDistribution, y: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=y.device.type, enabled=False):
            terms = [F.binary_cross_entropy(dist.exceedance(t).clamp(_EPS, 1 - _EPS),
                                            (y >= t).float(), reduction="none")
                     for t in self.thresholds]
            return torch.stack(terms).mean(0) if terms else torch.zeros_like(y)

    def soft_fss(self, dist: RainDistribution, y: torch.Tensor, window: int = 3,
                 max_threshold: float = 20.0, weights: torch.Tensor | None = None,
                 valid: torch.Tensor | None = None) -> torch.Tensor:
        weights = torch.ones_like(y) if weights is None else weights
        terms = []
        for tau in self.thresholds:
            if tau > max_threshold:
                continue
            pf, po, w = neighborhood_fractions(dist.exceedance(tau), (y >= tau).float(),
                                               weights, valid, window)
            num = ((pf - po).square() * w).sum()
            den = ((pf.square() + po.square()) * w).sum()
            terms.append(num / den.clamp(min=_EPS))
        return torch.stack(terms).mean() if terms else dist.p_wet.sum() * 0

    def gradient_loss(self, dist: RainDistribution, y: torch.Tensor,
                      weights: torch.Tensor | None = None,
                      valid: torch.Tensor | None = None) -> torch.Tensor:
        weights = torch.ones_like(y) if weights is None else weights
        w = effective_weights(y, weights, valid)
        pred = torch.log1p(dist.mean_mm())
        obs = torch.log1p(censor_rain_mm(y, self.floor))
        pred = torch.where(w > 0, pred, torch.zeros_like(pred))
        obs = torch.where(w > 0, obs, torch.zeros_like(obs))
        total = pred.sum() * 0
        # Uma aresta só contribui quando AMBOS os alvos vizinhos são válidos.
        for dim in (-2, -1):
            if y.shape[dim] < 2:
                continue
            length = y.shape[dim] - 1
            lo, hi = w.narrow(dim, 0, length), w.narrow(dim, 1, length)
            pair_w = torch.minimum(lo, hi)
            error = (torch.diff(pred, dim=dim) - torch.diff(obs, dim=dim)).abs()
            total = total + (error * pair_w).sum() / pair_w.sum().clamp(min=_EPS)
        return total

    def forward(self, raw: torch.Tensor, batch: dict) -> tuple[torch.Tensor, dict]:
        with torch.autocast(device_type=raw.device.type, enabled=False):
            y_raw = batch["y_rain_mm"].float().unsqueeze(2)
            valid = torch.isfinite(y_raw) & (y_raw >= 0)
            supplied_valid = batch.get("target_valid", batch.get("target_valid_mask"))
            if supplied_valid is not None:
                v = _expand_like(supplied_valid, y_raw)
                valid = valid & torch.isfinite(v) & (v > 0)
            # Sanitize BEFORE densities/gradients, not via NaN * 0.
            y = torch.where(valid, y_raw, torch.zeros_like(y_raw))
            safe_raw = torch.where(valid.expand_as(raw), raw.float(), torch.zeros_like(raw.float()))
            dist = RainDistribution(safe_raw, self.cfg.model.mixture_components,
                                    self.cfg.model.mixture_family, self.floor)
            w_reg = batch.get("regional_train_weights", torch.ones_like(batch["regional_weights"]))
            w_land, w_rmr = batch["land_fraction"] * w_reg, batch["rmr_weights"]

            def spatial(x):
                return (weighted_mean(x, w_reg, valid)
                        + self.lambda_land * weighted_mean(x, w_land, valid)
                        + self.lambda_rmr * weighted_mean(x, w_rmr, valid))

            loss_nll = spatial(self.nll(dist, y))
            loss_exc = spatial(self.exceedance_bce(dist, y))
            loss_rps = spatial(ordinal_rps_map(dist.class_probabilities(), y))
            loss_fss = self.soft_fss(dist, y, weights=w_reg, valid=valid)
            loss_grad = self.gradient_loss(dist, y, weights=w_reg, valid=valid)
            total = (self.w_nll * loss_nll + self.w_exc * loss_exc + self.w_rps * loss_rps
                     + self.w_fss * loss_fss + self.w_grad * loss_grad)
            parts = {"loss": float(total.detach()), "nll": float(loss_nll.detach()),
                     "exceedance": float(loss_exc.detach()), "rps": float(loss_rps.detach()),
                     "fss": float(loss_fss.detach()), "gradient": float(loss_grad.detach())}
            return total, parts


def cfg_floor(cfg) -> float:
    from config import DRIZZLE_FLOOR_MM
    return DRIZZLE_FLOOR_MM
