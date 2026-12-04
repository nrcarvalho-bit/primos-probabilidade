"""Contagem de primos: pi(x), proporção P_N = pi(N)/N e aproximações x/ln x e Li(x).

Rótulos usados nas docstrings: TEOREMA (demonstrado), CONJECTURA (não demonstrada),
heurística (modelo plausível, não demonstrado) e OBSERVAÇÃO EMPÍRICA (vista nos dados).
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from scipy.special import expi

from primos_prob._validation import require_int_in_range, require_real_array

MAX_N = 100_000_000
"""Maior ``n_max`` aceito (o crivo usa ~1 byte por número e a contagem ~8 bytes)."""

SCHOENFELD_MIN_X = 2657
"""Menor x para o qual a cota de Schoenfeld é enunciada."""

_LI_OF_2 = float(expi(math.log(2.0)))  # li(2) = 1,0451637801...


def prime_sieve(n_max: int) -> np.ndarray:
    """Crivo de Eratóstenes: indicadores de primalidade de 0 a ``n_max``.

    Pré-condições:
        n_max (int): 0 <= n_max <= MAX_N (``int`` ou inteiro do NumPy; não ``bool``).

    Pós-condições:
        Vetor booleano de comprimento n_max + 1 em que ``flags[k]`` é True se e só se k é primo.

    Invariantes:
        Função pura; mesma entrada, mesma saída.

    Complexidade: O(n_max log log n_max) operações e O(n_max) bytes; índices inteiros exatos.

    Erros:
        TypeError: n_max não é inteiro. ValueError: n_max fora de [0, MAX_N].
    """
    n = require_int_in_range(n_max, "n_max", min_value=0, max_value=MAX_N)
    flags = np.ones(n + 1, dtype=bool)
    flags[:2] = False
    for p in range(2, math.isqrt(n) + 1):
        if flags[p]:
            flags[p * p :: p] = False
    return flags


def prime_counting_array(n_max: int) -> np.ndarray:
    """Função de contagem pi(x) = #{primos <= x} para x = 0, 1, ..., n_max.

    Pré-condições: as de :func:`prime_sieve`.

    Pós-condições:
        Vetor int64 de comprimento n_max + 1, com zero nos índices 0 e 1 quando presentes.
        Os incrementos são 0 ou 1 e pi[n_max] é o total de primos até n_max.

    Invariantes: função pura.

    Erros: os de :func:`prime_sieve`.
    """
    return np.cumsum(prime_sieve(n_max), dtype=np.int64)


def _as_real_array(x: object, name: str, minimum: float) -> np.ndarray:
    arr = require_real_array(x, name)
    if np.any(arr < minimum):
        raise ValueError(f"{name} deve ser maior ou igual a {minimum:g}")
    return arr


def log_integral(x: float | np.ndarray) -> float | np.ndarray:
    """Integral logarítmica deslocada Li(x) = integral de 2 a x de dt / ln t.

    Calculada como li(x) - li(2), com li(x) = Ei(ln x) (``scipy.special.expi``).

    TEOREMA (teorema dos números primos, com resto de de la Vallée Poussin):
    pi(x) = Li(x) + O(x exp(-c sqrt(ln x))) para alguma constante c > 0.
    CONJECTURA (equivale à hipótese de Riemann): |pi(x) - Li(x)| = O(sqrt(x) ln x).

    Pré-condições: x finito e >= 2 (escalar ou vetor).
    Pós-condições: ``float`` (escalar) ou vetor de mesma forma; Li(2) = 0; estritamente crescente.
    Invariantes: função pura.
    Precisão: tempo linear no número de entradas. A subtração em float64 perde precisão
    relativa perto de 2, onde as parcelas quase coincidem.
    Erros: TypeError para dados não reais; ValueError para dados não finitos ou x < 2.
    """
    arr = _as_real_array(x, "x", 2.0)
    result = expi(np.log(arr)) - _LI_OF_2
    return float(result) if result.ndim == 0 else result


def x_over_log(x: float | np.ndarray) -> float | np.ndarray:
    """Aproximação clássica x / ln x.

    TEOREMA (Hadamard e de la Vallée Poussin, 1896): pi(x) / (x / ln x) -> 1. A convergência
    pode ser lenta.
    OBSERVAÇÃO EMPÍRICA: em x = 10^7, pi(x) / (x / ln x) fica próximo de 1,07.

    Pré-condições: x finito e >= 2. Pós-condições: ``float`` ou vetor de mesma forma.
    Invariantes: função pura. Erros: ValueError se x for não finito ou menor que 2.
    """
    arr = _as_real_array(x, "x", 2.0)
    result = arr / np.log(arr)
    return float(result) if result.ndim == 0 else result


def inverse_log(x: float | np.ndarray) -> float | np.ndarray:
    """Densidade heurística 1 / ln x.

    heurística (modelo de Cramér): cada inteiro n é primo "com probabilidade" 1 / ln n,
    de modo que pi(x) é aproximada por Li(x). Não é um resultado sobre um sorteio real:
    cada n é primo ou não é.
    TEOREMA associado: P_N = pi(N) / N é assintótico a 1 / ln N.

    Pré-condições: x finito e >= 2. Pós-condições: valores em (0, 1 / ln 2].
    Invariantes: função pura.
    Erros: ValueError se x for não finito ou menor que 2.
    """
    arr = _as_real_array(x, "x", 2.0)
    result = 1.0 / np.log(arr)
    return float(result) if result.ndim == 0 else result


def schoenfeld_bound(x: float | np.ndarray) -> float | np.ndarray:
    """Cota sqrt(x) ln(x) / (8 pi) de Schoenfeld (1976).

    TEOREMA CONDICIONAL: se a hipótese de Riemann for verdadeira, então
    |pi(x) - li(x)| < sqrt(x) ln(x) / (8 pi) para todo x >= 2657. A hipótese de Riemann
    segue em aberto, por isso a cota é tratada aqui como CONJECTURA para x grande.

    Pré-condições: x finito e >= SCHOENFELD_MIN_X (2657).
    Pós-condições: ``float`` ou vetor de mesma forma, positivo.
    Invariantes: função pura. Erros: ValueError se x for não finito ou menor que 2657.
    """
    arr = _as_real_array(x, "x", float(SCHOENFELD_MIN_X))
    result = np.sqrt(arr) * np.log(arr) / (8.0 * math.pi)
    return float(result) if result.ndim == 0 else result


def log_spaced_points(n_max: int, n_points: int = 400) -> np.ndarray:
    """Inteiros distintos, espaçados em escala logarítmica, de 10 até ``n_max``.

    Pré-condições: 10 <= n_max <= 2**53; n_points >= 2 (inteiros, não ``bool``).
    Pós-condições: vetor int64 estritamente crescente, primeiro valor 10, último ``n_max``,
        com no máximo ``n_points`` elementos (repetições após o arredondamento são removidas).
    Invariantes: função pura. Erros: TypeError (não inteiro); ValueError (fora da faixa).
    """
    top = require_int_in_range(n_max, "n_max", min_value=10, max_value=2**53)
    count = require_int_in_range(n_points, "n_points", min_value=2)
    grid = np.logspace(1.0, math.log10(top), count)
    grid[0], grid[-1] = 10, top
    return np.unique(np.rint(np.minimum(grid, top)).astype(np.int64))


class CountingSummary(NamedTuple):
    """Valores de pi(x) e de suas aproximações em pontos x (todos os vetores têm o mesmo tamanho).

    ``rel_err_*`` = (aproximação - pi(x)) / pi(x); ``li_minus_pi`` = Li(x) - pi(x).
    """

    x: np.ndarray
    pi: np.ndarray
    density: np.ndarray
    inverse_log: np.ndarray
    x_over_log: np.ndarray
    li: np.ndarray
    rel_err_x_over_log: np.ndarray
    rel_err_li: np.ndarray
    li_minus_pi: np.ndarray


def counting_summary(pi_values: np.ndarray, xs: np.ndarray) -> CountingSummary:
    """Compara pi(x) com x / ln x, 1 / ln x e Li(x) nos pontos ``xs``.

    Pré-condições:
        pi_values: vetor 1D de inteiros com pi[0] = pi[1] = 0, pi[2] = 1 e incrementos em {0, 1},
            como devolvido por :func:`prime_counting_array`.
        xs: vetor 1D não vazio de inteiros com 2 <= x <= len(pi_values) - 1.

    Pós-condições:
        ``density`` = pi(x) / x (a proporção P_N de primos em {1, ..., N} com N = x);
        os demais campos seguem a definição de :class:`CountingSummary`.

    Invariantes: as entradas não são alteradas.

    Erros:
        ValueError: ``pi_values`` não é uma função de contagem válida, ``xs`` vazio ou fora
            da faixa. TypeError: ``xs`` com tipo não inteiro.
    """
    pi_arr = np.asarray(pi_values)
    if pi_arr.ndim != 1 or pi_arr.size < 3 or not np.issubdtype(pi_arr.dtype, np.integer):
        raise ValueError("pi_values deve ser um vetor 1D de inteiros com pelo menos 3 elementos")
    steps = np.diff(pi_arr)
    if tuple(pi_arr[:3]) != (0, 0, 1) or np.any((steps < 0) | (steps > 1)):
        raise ValueError("pi_values não é uma função de contagem de primos válida")
    x_arr = np.asarray(xs)
    if x_arr.ndim != 1 or x_arr.size == 0:
        raise ValueError("xs deve ser um vetor 1D não vazio")
    if not np.issubdtype(x_arr.dtype, np.integer):
        raise TypeError("xs deve conter inteiros")
    if x_arr.min() < 2 or x_arr.max() > pi_arr.size - 1:
        raise ValueError(f"xs deve estar em [2, {pi_arr.size - 1}]")
    x_int = x_arr.astype(np.int64)
    pi_x = pi_arr[x_int].astype(np.int64)
    approx_xl = x_over_log(x_int.astype(float))
    li = log_integral(x_int.astype(float))
    return CountingSummary(
        x=x_int,
        pi=pi_x,
        density=pi_x / x_int,
        inverse_log=inverse_log(x_int.astype(float)),
        x_over_log=approx_xl,
        li=li,
        rel_err_x_over_log=(approx_xl - pi_x) / pi_x,
        rel_err_li=(li - pi_x) / pi_x,
        li_minus_pi=li - pi_x,
    )
