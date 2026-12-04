"""Estatística: variâncias, erro padrão, escore z e qui-quadrado de aderência."""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from scipy.stats import binom, chi2

from primos_prob._validation import (
    require_int_in_range,
    require_integer_vector,
    require_real,
    require_real_array,
)


def _require_probability(value: object, name: str) -> float:
    """Exige um número real finito em [0, 1] (nunca bool)."""
    value = require_real(value, name)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} deve estar em [0, 1], recebido {value}")
    return value


def hypergeom_variance(N: int, K: int, n: int) -> float:
    """Variância da hipergeométrica: n (K/N) (1 - K/N) (N - n) / (N - 1).

    Pré-condições:
        N (int): N >= 2. K (int): 0 <= K <= N. n (int): 0 <= n <= N.

    Pós-condições:
        Retorna float >= 0. Calculada com inteiros exatos e uma única divisão final.

    Invariantes:
        Função pura. É igual a binomial_variance(n, K/N) * finite_population_correction(N, n).

    Erros:
        TypeError: argumento não é int (ou é bool).
        ValueError: precondição de faixa violada.
    """
    N = require_int_in_range(N, "N", min_value=2)
    K = require_int_in_range(K, "K", min_value=0, max_value=N)
    n = require_int_in_range(n, "n", min_value=0, max_value=N)
    return (n * K * (N - K) * (N - n)) / (N * N * (N - 1))


def binomial_variance(n: int, p: float) -> float:
    """Variância da binomial: n p (1 - p).

    Pré-condições:
        n (int): n >= 0. p (float): em [0, 1].

    Pós-condições:
        Retorna float >= 0.

    Invariantes:
        Função pura.

    Erros:
        TypeError: n não é int (ou é bool); p não é número real.
        ValueError: n < 0 ou p fora de [0, 1].
    """
    n = require_int_in_range(n, "n", min_value=0)
    p = _require_probability(p, "p")
    return n * p * (1.0 - p)


def finite_population_correction(N: int, n: int) -> float:
    """Fator de correção de população finita: (N - n) / (N - 1).

    Pré-condições:
        N (int): N >= 2. n (int): 0 <= n <= N.

    Pós-condições:
        Retorna float em [0, N / (N - 1)]. Para n >= 1, o fator está em [0, 1].

    Invariantes:
        Função pura.

    Erros:
        TypeError: argumento não é int (ou é bool).
        ValueError: precondição de faixa violada.
    """
    N = require_int_in_range(N, "N", min_value=2)
    n = require_int_in_range(n, "n", min_value=0, max_value=N)
    return (N - n) / (N - 1)


def binomial_pmf(k: int, n: int, p: float) -> float:
    """Função de massa da binomial (sorteio COM reposição): C(n,k) p^k (1-p)^(n-k).

    Pré-condições:
        n (int): n >= 0. k (int): 0 <= k <= n. p (float): em [0, 1].

    TEOREMA: para n ensaios de Bernoulli independentes e com a mesma probabilidade p,
    a massa exata é C(n, k) p^k (1-p)^(n-k).

    Pós-condições:
        Retorna aproximação float em [0, 1]. A soma pode diferir de 1 por arredondamento.
        Usa SciPy em n grande ou sob risco de underflow no produto direto. Massas abaixo
        do menor subnormal podem arredondar para zero.

    Invariantes:
        Função pura.

    Erros:
        TypeError: k ou n não são int (ou são bool); p não é número real.
        ValueError: precondição de faixa violada.
    """
    n = require_int_in_range(n, "n", min_value=0)
    k = require_int_in_range(k, "k", min_value=0, max_value=n)
    p = _require_probability(p, "p")
    if p == 0 or p == 1:
        return float(k == (n if p == 1 else 0))
    # Para n <= 1024, todo coeficiente C(n, k) cabe em float64.
    if n <= 1024:
        probability = math.comb(n, k) * p**k * (1.0 - p) ** (n - k)
        if probability > 0:
            return probability
    return float(binom.pmf(k, n, p))


def standard_error_proportion(p: float, n_sims: int) -> float:
    """Erro padrão de uma frequência simulada: sqrt(p (1 - p) / n_sims).

    Pré-condições:
        p (float): em [0, 1]. n_sims (int): n_sims >= 1.

    Pós-condições:
        Retorna float >= 0.

    Invariantes:
        Função pura.

    Erros:
        TypeError: p não é número real; n_sims não é int (ou é bool).
        ValueError: p fora de [0, 1] ou n_sims < 1.
    """
    p = _require_probability(p, "p")
    n_sims = require_int_in_range(n_sims, "n_sims", min_value=1)
    return math.sqrt(p * (1.0 - p) / n_sims)


def _validated_counts(observed_counts: object) -> np.ndarray:
    try:
        counts = require_integer_vector(observed_counts, "observed_counts")
    except TypeError as error:
        raise ValueError("observed_counts deve conter inteiros não negativos") from error
    if counts.size == 0 or np.any(counts < 0):
        raise ValueError("observed_counts deve ser um vetor não vazio de inteiros não negativos")
    total = sum(map(int, counts))
    if total > np.iinfo(np.int64).max:
        raise ValueError("a soma de observed_counts excede o limite de int64")
    if total < 1:
        raise ValueError("observed_counts deve ter ao menos uma observação")
    return counts.astype(np.int64, copy=False)


def _validated_probabilities(probabilities: object, size: int) -> np.ndarray:
    probs = require_real_array(probabilities, "probabilities")
    if probs.ndim != 1 or probs.size != size:
        raise ValueError("probabilities deve ser 1D e ter o mesmo tamanho de observed_counts")
    if np.any(probs < 0.0) or np.any(probs > 1.0):
        raise ValueError("probabilities deve conter valores finitos em [0, 1]")
    return probs


def z_scores(observed_counts: object, probabilities: object) -> np.ndarray:
    """Escore z de cada categoria: (O_k - n p_k) / sqrt(n p_k (1 - p_k)).

    Mede quantos erros padrão a contagem observada se afasta da esperada, tratando cada
    categoria isoladamente (marginal binomial).

    Pré-condições:
        observed_counts: vetor 1D de inteiros >= 0 com soma n >= 1.
        probabilities: vetor 1D, mesmo tamanho, valores em (0, 1) estritamente.

    Pós-condições:
        Retorna array float do mesmo tamanho.

    Invariantes:
        Entradas não são alteradas.

    Erros:
        ValueError: formato, tamanho ou faixa inválidos; alguma probabilidade 0 ou 1.
    """
    counts = _validated_counts(observed_counts)
    probs = _validated_probabilities(probabilities, counts.size)
    if np.any(probs <= 0.0) or np.any(probs >= 1.0):
        raise ValueError("probabilities deve estar estritamente em (0, 1) para o escore z")
    n = int(counts.sum())
    return (counts - n * probs) / np.sqrt(n * probs * (1.0 - probs))


class ChiSquareResult(NamedTuple):
    """Resultado do teste qui-quadrado de aderência."""

    statistic: float
    dof: int
    p_value: float
    groups: tuple[tuple[int, int], ...]  # intervalos [início, fim) de categorias agrupadas


def chi_square_gof(
    observed_counts: object, probabilities: object, min_expected: float = 5.0
) -> ChiSquareResult:
    """Teste qui-quadrado de aderência de contagens observadas a probabilidades dadas.

    Agrupa categorias vizinhas, da esquerda para a direita, até que cada grupo tenha
    contagem esperada >= ``min_expected``; a sobra final é unida ao último grupo.
    Estatística: soma de (O - E)^2 / E nos grupos; graus de liberdade = grupos - 1
    (nenhum parâmetro estimado dos dados).

    TEOREMA assintótico de Pearson: o referencial qui-quadrado vale no limite sob a
    hipótese nula com observações independentes e probabilidades conhecidas. O agrupamento
    usa somente as probabilidades sob a hipótese nula e o tamanho da amostra. O mínimo 5
    é uma heurística para a qualidade da aproximação em uma amostra finita.
    Complexidade: O(k) tempo e memória para k categorias. As somas de contagens são
    exatas até int64; as contagens esperadas e o valor-p são aproximações em float64.

    Pré-condições:
        observed_counts: vetor 1D de inteiros >= 0, com soma positiva que cabe em int64.
        probabilities: vetor 1D, mesmo tamanho, valores em [0, 1] com soma 1 (tol. 1e-9).
        min_expected (float): finito e > 0.

    Pós-condições:
        Retorna ChiSquareResult com statistic >= 0, dof >= 1, p_value em [0, 1] e os grupos.

    Invariantes:
        Entradas não são alteradas.

    Erros:
        TypeError: probabilidades ou min_expected não reais.
        ValueError: formato, total, suporte, soma ou mínimo inválido; menos de dois grupos.
    """
    counts = _validated_counts(observed_counts)
    probs = _validated_probabilities(probabilities, counts.size)
    if not math.isclose(float(probs.sum()), 1.0, abs_tol=1e-9):
        raise ValueError(f"probabilities deve somar 1, soma = {probs.sum()}")
    if np.any((probs == 0) & (counts > 0)):
        raise ValueError("observed_counts contém observações fora do suporte de probabilities")
    min_expected = require_real(min_expected, "min_expected")
    if min_expected <= 0:
        raise ValueError("min_expected deve ser finito e > 0")

    expected = counts.sum() * probs
    groups: list[tuple[int, int]] = []
    start, accumulated = 0, 0.0
    for i, e in enumerate(expected):
        accumulated += float(e)
        if accumulated >= min_expected:
            groups.append((start, i + 1))
            start, accumulated = i + 1, 0.0
    if start < counts.size:
        if groups:
            groups[-1] = (groups[-1][0], counts.size)
        else:
            groups = [(0, counts.size)]
    if len(groups) < 2:
        raise ValueError("categorias insuficientes após agrupar (são necessários >= 2 grupos)")

    obs_g = np.array([counts[a:b].sum() for a, b in groups], dtype=float)
    exp_g = np.array([expected[a:b].sum() for a, b in groups], dtype=float)
    statistic = float(np.sum((obs_g - exp_g) ** 2 / exp_g))
    dof = len(groups) - 1
    return ChiSquareResult(statistic, dof, float(chi2.sf(statistic, dof)), tuple(groups))
