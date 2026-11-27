"""Análise das trajetórias da probabilidade condicional: resumo empírico e lei exata."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from primos_prob._validation import require_int_in_range
from primos_prob.stats import hypergeom_variance
from primos_prob.theory import hypergeom_pmf

DEFAULT_LEVELS = (0.05, 0.25, 0.75, 0.95)


class PathSummary(NamedTuple):
    """Resumo por rodada de um conjunto de trajetórias (frações em [0, 1])."""

    mean: np.ndarray  # (n_rounds,)
    variance: np.ndarray  # (n_rounds,), variância amostral (ddof=1)
    levels: tuple[float, ...]
    quantiles: np.ndarray  # (len(levels), n_rounds)


def require_paths(paths: object) -> np.ndarray:
    """Valida e devolve ``paths`` como array float 2D (n_paths, n_rounds) em [0, 1]."""
    arr = np.asarray(paths, dtype=float)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError("paths deve ser uma matriz 2D (n_trajetorias, n_rodadas) não vazia")
    if not np.all(np.isfinite(arr)):
        raise ValueError("paths deve conter apenas valores finitos")
    if arr.min() < 0.0 or arr.max() > 1.0:
        raise ValueError("paths deve estar em [0, 1] (fração, não porcentagem)")
    return arr


def summarize_paths(
    paths: np.ndarray, levels: Sequence[float] = DEFAULT_LEVELS
) -> PathSummary:
    """Média, variância amostral e quantis, rodada a rodada.

    Pré-condições:
        paths: matriz 2D (n_paths >= 2, n_rounds >= 1), finita, valores em [0, 1].
        levels: níveis estritamente crescentes em (0, 1).

    Pós-condições:
        ``PathSummary`` com vetores de comprimento ``n_rounds``; quantis com interpolação
        linear de ``numpy.quantile``. Em cada rodada, mínimo <= quantis <= máximo.

    Invariantes:
        ``paths`` não é alterado.

    Erros:
        ValueError: ``paths`` inválido, menos de 2 trajetórias ou ``levels`` inválidos.
    """
    arr = require_paths(paths)
    if arr.shape[0] < 2:
        raise ValueError("são necessárias ao menos 2 trajetórias para a variância amostral")
    lv = tuple(float(x) for x in levels)
    increasing = all(b > a for a, b in zip(lv, lv[1:], strict=False))
    if len(lv) == 0 or not increasing or any(not 0.0 < x < 1.0 for x in lv):
        raise ValueError("levels deve ser crescente, com valores estritamente em (0, 1)")
    return PathSummary(
        mean=arr.mean(axis=0),
        variance=arr.var(axis=0, ddof=1),
        levels=lv,
        quantiles=np.quantile(arr, lv, axis=0),
    )


def conditional_probability_distribution(
    n_total: int, n_primes: int, round_number: int
) -> tuple[np.ndarray, np.ndarray]:
    """Lei exata de p_r = (K - b) / (N - (r - 1)), com b ~ Hipergeométrica(N, K, r - 1).

    TEOREMA: antes da rodada r já saíram r - 1 elementos; o número b de primos entre eles é
    hipergeométrico, e p_r é função afim de b.

    Pré-condições:
        n_total (int) >= 1; 0 <= n_primes <= n_total; 1 <= round_number <= n_total.

    Pós-condições:
        ``(values, probs)``: valores possíveis de p_r (fração, ordem crescente) e suas
        probabilidades, que somam 1 (tol. 1e-12). Só entram valores de suporte possível.

    Invariantes:
        Função pura. E[p_r] = K/N para todo r.

    Erros:
        TypeError: argumentos não inteiros (ou bool). ValueError: fora das faixas.
    """
    n_total = require_int_in_range(n_total, "n_total", min_value=1)
    n_primes = require_int_in_range(n_primes, "n_primes", min_value=0, max_value=n_total)
    round_number = require_int_in_range(
        round_number, "round_number", min_value=1, max_value=n_total
    )
    drawn = round_number - 1
    b_min = max(0, drawn - (n_total - n_primes))
    b_max = min(drawn, n_primes)
    b_values = np.arange(b_max, b_min - 1, -1)  # b decrescente => p crescente
    probs = np.array([hypergeom_pmf(int(b), n_total, n_primes, drawn) for b in b_values])
    values = (n_primes - b_values) / (n_total - drawn)
    return values.astype(float), probs


def conditional_probability_variance(n_total: int, n_primes: int, round_number: int) -> float:
    """Variância exata de p_r: Var(b) / (N - (r - 1))^2, com b hipergeométrico.

    Pré-condições: n_total >= 2; 0 <= n_primes <= n_total; 1 <= round_number <= n_total.
    Pós-condições: float >= 0; vale 0 na rodada 1 (p_1 = K/N é constante).
    Invariantes: função pura.
    Erros: TypeError (não inteiro ou bool); ValueError (fora das faixas).
    """
    n_total = require_int_in_range(n_total, "n_total", min_value=2)
    n_primes = require_int_in_range(n_primes, "n_primes", min_value=0, max_value=n_total)
    round_number = require_int_in_range(
        round_number, "round_number", min_value=1, max_value=n_total
    )
    drawn = round_number - 1
    return hypergeom_variance(n_total, n_primes, drawn) / (n_total - drawn) ** 2
