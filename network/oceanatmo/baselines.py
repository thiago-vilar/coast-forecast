"""Baselines obrigatórios.

A escada de ablação A0→A10 compara variantes da própria rede. Sem referência
externa, 250 milhões de parâmetros podem ficar abaixo de um previsor trivial e
ninguém percebe. Estes são os quatro pisos:

``PersistenceForecast``  ŷ(D+k) = tp(D−1) para todo k. No teste 2022–2025 sobre
    o valor depende do catálogo e da máscara congelada; recalcule junto à rede.
``ClimatologyForecast``  frequência de excedência por pixel e dia do ano,
    estimada **somente** nos anos de treino da dobra.
``PersistenceProbabilistic``  persistência suavizada em probabilidade, para
    comparação justa contra saída probabilística.

Um baseline tabular (gradient boosting sobre as derivadas) fica fora deste
módulo por depender de biblioteca externa; o gancho é ``TabularBaseline``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PersistenceForecast:
    """Determinístico: repete o último dia observado em todos os leads."""
    thresholds: tuple[float, ...]

    def exceedance(self, last_observed_mm: np.ndarray, n_leads: int,
                   threshold: float) -> np.ndarray:
        """``last_observed_mm`` [B, H, W] -> [B, L, 1, H, W] com 0/1."""
        event = (last_observed_mm >= threshold).astype(np.float32)
        return np.repeat(event[:, None, None], n_leads, axis=1)

    def mean_mm(self, last_observed_mm: np.ndarray, n_leads: int) -> np.ndarray:
        return np.repeat(last_observed_mm[:, None, None], n_leads, axis=1)


class ClimatologyForecast:
    """Frequência de excedência por pixel e dia do ano, suavizada por janela.

    Ajustada apenas nos anos de treino da dobra; nunca vê validação nem teste.
    """

    def __init__(self, thresholds: tuple[float, ...], smooth_days: int = 15):
        self.thresholds = thresholds
        self.smooth = smooth_days
        self.table: dict[float, np.ndarray] = {}     # tau -> [366, H, W]
        self.mean_table: np.ndarray | None = None
        self.valid_table: np.ndarray | None = None
        self.fit_years: tuple[int, ...] = ()

    @staticmethod
    def date_index(date) -> int:
        """Calendário bissexto de referência: março não muda de índice entre anos."""
        date = np.datetime64(date, "D")
        return int((np.datetime64("2000-" + str(date)[5:]) - np.datetime64("2000-01-01"))
                   / np.timedelta64(1, "D"))

    def fit(self, axis, years: list[int], target_slices, thresholds=None) -> "ClimatologyForecast":
        """``axis`` é um ``DayAxis``; lê ``tp`` no recorte-alvo dos anos dados."""
        import datetime as dt
        self.fit_years = tuple(sorted(set(int(y) for y in years)))
        if not self.fit_years:
            raise ValueError("climatologia sem anos de treino")
        taus = thresholds or self.thresholds
        ys, xs = target_slices
        counts = {t: None for t in taus}
        totals = None
        mean_acc = None
        for year in years:
            g0 = axis.index(np.datetime64(f"{year}-01-01"))
            g1 = axis.index(np.datetime64(f"{year}-12-31")) + 1
            block = axis.read_range("tp", g0, g1, ys, xs) * 1000.0
            for i in range(block.shape[0]):
                doy = self.date_index(np.datetime64(f"{year}-01-01") + np.timedelta64(i, "D"))
                if mean_acc is None:
                    mean_acc = np.zeros((366,) + block.shape[1:], np.float32)
                    totals = np.zeros_like(mean_acc)
                valid = np.isfinite(block[i]) & (block[i] >= 0)
                totals[doy] += valid
                mean_acc[doy] += np.where(valid, block[i], 0)
                for t in taus:
                    if counts[t] is None:
                        counts[t] = np.zeros((366,) + block.shape[1:], np.float32)
                    counts[t][doy] += valid & (block[i] >= t)
        if totals is None:
            raise ValueError("climatologia sem anos de treino")
        den = self._smooth(totals)
        self.valid_table = den > 0
        self.mean_table = np.divide(self._smooth(mean_acc), den,
                                    out=np.zeros_like(den), where=den > 0)
        for t in taus:
            self.table[t] = np.divide(self._smooth(counts[t]), den,
                                      out=np.zeros_like(den), where=den > 0)
        return self

    def validate_evaluation_years(self, years) -> None:
        overlap = sorted(set(int(y) for y in years) & set(self.fit_years))
        if overlap:
            raise ValueError(
                "climatologia contaminada: anos de ajuste também aparecem na avaliação: "
                f"{overlap}"
            )

    def _smooth(self, arr: np.ndarray) -> np.ndarray:
        k = self.smooth
        if k == 0:
            return arr
        pad = np.concatenate([arr[-k:], arr, arr[:k]], axis=0)       # circular no ano
        kernel = np.ones(2 * k + 1, np.float32) / (2 * k + 1)
        out = np.empty_like(arr)
        for i in range(arr.shape[0]):
            out[i] = np.tensordot(kernel, pad[i:i + 2 * k + 1], axes=(0, 0))
        return out

    def exceedance(self, issue_dates: np.ndarray, n_leads: int,
                   threshold: float) -> np.ndarray:
        table = self.table[threshold]
        return self._lookup(table, issue_dates, n_leads)

    def _lookup(self, table, issue_dates, n_leads):
        dates = np.asarray(issue_dates, dtype="datetime64[D]")
        return np.stack([np.stack([table[self.date_index(d + np.timedelta64(l, "D"))]
                                  for l in range(n_leads)]) for d in dates])[:, :, None]

    def mean_mm(self, issue_dates, n_leads):
        return self._lookup(self.mean_table, issue_dates, n_leads)

    def validity(self, issue_dates, n_leads):
        return self._lookup(self.valid_table, issue_dates, n_leads)

    def class_probabilities(self, issue_dates, n_leads):
        from config import RAIN_CLASS_BOUNDARIES_MM
        exc = [self.exceedance(issue_dates, n_leads, t) for t in RAIN_CLASS_BOUNDARIES_MM]
        return np.concatenate([1-exc[0]] + [a-b for a,b in zip(exc, exc[1:])] + [exc[-1]], axis=2)


class TabularBaseline:
    """Gancho para o baseline B2 (gradient boosting sobre derivadas).

    Mantido como interface para que o protocolo de avaliação já o reserve na
    matriz de comparação, mesmo antes de a implementação existir.
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "B2 exige uma biblioteca de gradient boosting. Implemente aqui, "
            "consumindo as mesmas derivadas do loader e o mesmo split da dobra."
        )
