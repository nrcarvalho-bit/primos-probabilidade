"""Estrutura dos primos: lacunas entre primos consecutivos e distribuição em classes de resíduos.

Rótulos usados nas docstrings: TEOREMA (demonstrado), CONJECTURA (não demonstrada),
heurística (modelo plausível, não demonstrado) e OBSERVAÇÃO EMPÍRICA (vista nos dados).
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from scipy.integrate import quad

from primos_prob._validation import (
    require_int_in_range,
    require_integer_vector,
    require_real,
    require_real_array,
)
from primos_prob.prime_counting import MAX_N, log_spaced_points, prime_sieve

TWIN_PRIME_CONSTANT = 0.6601618158468696
"""Constante C2 dos primos gêmeos de Hardy e Littlewood."""


def prime_array(n_max: int) -> np.ndarray:
    """Primos <= ``n_max`` em ordem crescente.

    Pré-condições: 2 <= n_max <= MAX_N (inteiro, não ``bool``).
    Pós-condições: vetor int64 estritamente crescente cujo último elemento é o maior primo
        <= n_max. Invariantes: função pura.
    Erros: TypeError (não inteiro); ValueError (fora da faixa).
    """
    n = require_int_in_range(n_max, "n_max", min_value=2, max_value=MAX_N)
    return np.flatnonzero(prime_sieve(n)).astype(np.int64)


def _require_primes(primes: np.ndarray, minimum_size: int = 2) -> np.ndarray:
    try:
        arr = require_integer_vector(primes, "primes")
    except TypeError as error:
        raise ValueError("primes deve ser um vetor de inteiros") from error
    if arr.size < minimum_size:
        raise ValueError(f"primes deve conter ao menos {minimum_size} elementos")
    if arr[0] < 2 or np.any(arr[1:] <= arr[:-1]):
        raise ValueError("primes deve ser estritamente crescente e começar em 2 ou mais")
    if int(arr[-1]) > np.iinfo(np.int64).max:
        raise ValueError("primes excede o limite de int64")
    return arr.astype(np.int64, copy=False)


# ---------------------------------------------------------------- lacunas


def prime_gaps(primes: np.ndarray) -> np.ndarray:
    """Lacunas g_n = p_(n+1) - p_n entre primos consecutivos.

    TEOREMA: após g = 1 (entre 2 e 3), toda lacuna é par. TEOREMA (Bertrand): p_(n+1) < 2 p_n.
    TEOREMA (Euclides): há lacunas arbitrariamente grandes (n! + 2, ..., n! + n são compostos).
    TEOREMA (Zhang, Maynard e Polymath8b): lacunas <= 246 ocorrem infinitas vezes.
    CONJECTURA: lacunas iguais a 2 (primos gêmeos) ocorrem infinitas vezes.

    Pré-condições: ``primes`` 1D de inteiros, estritamente crescente, >= 2, com >= 2 elementos.
    Pós-condições: vetor int64 de comprimento len(primes) - 1, todos positivos.
    Invariantes: ``primes`` não é alterado. Erros: ValueError se a pré-condição falhar.
    """
    return np.diff(_require_primes(primes))


def normalized_gaps(primes: np.ndarray, min_prime: int = 1000) -> np.ndarray:
    """Lacunas normalizadas g_n / ln p_n, para os primos p_n >= ``min_prime``.

    TEOREMA: a lacuna média até x é x / pi(x) ~ ln x (consequência do teorema dos números
    primos). heurística (modelo de Cramér): g / ln p seguiria aproximadamente a lei
    exponencial de média 1 quando p é grande. OBSERVAÇÃO EMPÍRICA: a média fica perto de 1,
    mas a dispersão é menor que a da exponencial (as lacunas são mais regulares).

    Pré-condições: ``primes`` válido (ver :func:`prime_gaps`); ``min_prime`` >= 2 (inteiro) e
        pelo menos um primo p_n >= min_prime que tenha sucessor em ``primes``.
    Pós-condições: vetor float64 positivo, um valor por primo selecionado.
    Invariantes: entradas não são alteradas. Erros: TypeError, ValueError.
    """
    arr = _require_primes(primes)
    start = require_int_in_range(min_prime, "min_prime", min_value=2)
    gaps = np.diff(arr)
    base = arr[:-1]
    keep = base >= start
    if not np.any(keep):
        raise ValueError("nenhum primo >= min_prime com sucessor em primes")
    return gaps[keep] / np.log(base[keep].astype(float))


def record_gaps(primes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lacunas recordes: cada lacuna estritamente maior que todas as anteriores.

    Pré-condições: ``primes`` válido (ver :func:`prime_gaps`).
    Pós-condições: ``(gaps, starts)`` int64 de mesmo tamanho, ``gaps`` estritamente crescente;
        ``starts[i]`` é o primo em que a lacuna ``gaps[i]`` começa. O primeiro recorde é (1, 2)
        quando ``primes`` começa em 2.
    Invariantes: entradas não são alteradas. Erros: ValueError.
    """
    arr = _require_primes(primes)
    gaps = np.diff(arr)
    running_max = np.maximum.accumulate(gaps)
    is_record = np.concatenate(([True], gaps[1:] > running_max[:-1]))
    return gaps[is_record], arr[:-1][is_record]


def cramer_ratio(gap: np.ndarray, start: np.ndarray) -> np.ndarray:
    """Razão g / (ln p)^2 de lacunas recordes.

    CONJECTURA (Cramér): limsup g / (ln p)^2 = 1. OBSERVAÇÃO EMPÍRICA: nos dados disponíveis
    as razões das lacunas recordes com p >= 1000 ficam abaixo de 1.

    Pré-condições: vetores 1D de mesmo tamanho, ``gap`` >= 1 e ``start`` >= 2.
    Pós-condições: vetor float64 positivo de mesmo tamanho. Erros: ValueError.
    """
    g = require_real_array(gap, "gap")
    p = require_real_array(start, "start")
    if g.ndim != 1 or g.shape != p.shape or g.size == 0 or np.any(g < 1) or np.any(p < 2):
        raise ValueError("gap e start devem ser vetores 1D não vazios, de mesmo tamanho, g >= 1")
    return g / np.log(p) ** 2


def twin_prime_count(primes: np.ndarray) -> int:
    """Número de pares de primos gêmeos (p, p + 2) com ambos em ``primes``.

    OBSERVAÇÃO EMPÍRICA: pi_2(10^7) = 58 980. Pré-condições: as de :func:`prime_gaps`.
    Pós-condições: inteiro >= 0. Erros: ValueError.
    """
    return int(np.sum(np.diff(_require_primes(primes)) == 2))


def twin_prime_estimate(x: float) -> float:
    """Estimativa de Hardy e Littlewood 2 C2 * integral de 2 a x de dt / (ln t)^2.

    CONJECTURA (Hardy-Littlewood, 1923): pi_2(x) ~ 2 C2 * integral de 2 a x de dt / (ln t)^2.
    Não demonstrada; nem se sabe se há infinitos primos gêmeos.

    Pré-condições: x real finito e >= 2. Pós-condições: float não negativo, zero em x = 2.
    Precisão: quadratura adaptativa em float64; tolerâncias são as da rotina scipy.integrate.quad.
    Erros: TypeError para tipo inválido, ValueError para x não finito ou x < 2.
    """
    value = require_real(x, "x")
    if value < 2:
        raise ValueError("x deve ser finito e >= 2")
    integral, _ = quad(lambda t: 1.0 / math.log(t) ** 2, 2.0, value, limit=500)
    return 2.0 * TWIN_PRIME_CONSTANT * integral


# ---------------------------------------------------------------- resíduos


def coprime_residues(modulus: int) -> np.ndarray:
    """Classes a em [1, m) com mdc(a, m) = 1 (as únicas que contêm infinitos primos).

    TEOREMA (Dirichlet): se mdc(a, m) = 1, há infinitos primos p congruentes a a módulo m.
    TEOREMA (teorema dos números primos em progressões): cada uma dessas phi(m) classes tem
    densidade 1 / phi(m) entre os primos.

    Pré-condições: modulus inteiro >= 2 (não ``bool``). Pós-condições: vetor int64 crescente
    com phi(modulus) elementos. Erros: TypeError, ValueError.
    """
    m = require_int_in_range(modulus, "modulus", min_value=2)
    return np.array([a for a in range(1, m) if math.gcd(a, m) == 1], dtype=np.int64)


def residue_class_counts(primes: np.ndarray, modulus: int) -> tuple[np.ndarray, np.ndarray]:
    """Contagem de primos em cada classe coprima com ``modulus``.

    Pré-condições: ``primes`` válido; ``modulus`` inteiro >= 2.
    Pós-condições: ``(classes, counts)``; ``counts[i]`` = número de primos p de ``primes`` com
        p % modulus == classes[i]. Primos que dividem o módulo (nenhuma classe coprima) ficam
        de fora, então sum(counts) = len(primes) - #{primos que dividem modulus}.
    Invariantes: entradas não são alteradas. Erros: ValueError, TypeError.
    """
    arr = _require_primes(primes, 1)
    classes = coprime_residues(modulus)
    remainders = arr % int(modulus)
    return classes, np.array([np.sum(remainders == a) for a in classes], dtype=np.int64)


def class_relative_deviation(counts: np.ndarray) -> np.ndarray:
    """Desvio relativo (contagem - média) / média de cada classe.

    OBSERVAÇÃO EMPÍRICA: até 10^7 os desvios ficam em torno de 0,1 % ou menos para m = 3, 4, 8, 10.

    Pré-condições: vetor 1D de inteiros >= 0 com média positiva. Pós-condições: vetor float64
    de mesmo tamanho cuja média é 0. Erros: ValueError.
    """
    c = require_real_array(require_integer_vector(counts, "counts"), "counts")
    if c.ndim != 1 or c.size == 0 or np.any(c < 0) or c.mean() <= 0:
        raise ValueError("counts deve ser um vetor 1D não vazio, não negativo, com média > 0")
    mean = c.mean()
    return (c - mean) / mean


def chebyshev_walk(primes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Diferença D(p) = pi(p; 4, 3) - pi(p; 4, 1) em cada primo ímpar p.

    OBSERVAÇÃO EMPÍRICA (viés de Chebyshev): D(p) > 0 para quase todo p testado; a primeira
    inversão (D < 0) ocorre em p = 26 861 (Leech, 1957). TEOREMA (Littlewood, 1914): D muda de
    sinal infinitas vezes. TEOREMA CONDICIONAL (Rubinstein e Sarnak, 1994; supõe a hipótese
    de Riemann generalizada e uma hipótese de independência linear): D > 0 em cerca de 99,59 %
    (densidade logarítmica) dos x.

    Pré-condições: ``primes`` válido. Pós-condições: ``(odd_primes, D)`` de mesmo tamanho,
        sem o primo 2; D[-1] = pi(x; 4, 3) - pi(x; 4, 1) com x o último primo.
    Erros: ValueError (inclusive se não houver primo ímpar).
    """
    arr = _require_primes(primes)
    odd = arr[arr > 2]
    if odd.size == 0:
        raise ValueError("primes deve conter algum primo ímpar")
    return odd, np.cumsum(np.where(odd % 4 == 3, 1, -1), dtype=np.int64)


def first_chebyshev_reversal(primes: np.ndarray) -> int | None:
    """Primeiro primo p com pi(p; 4, 1) > pi(p; 4, 3), ou ``None`` se não ocorre em ``primes``."""
    odd, diff = chebyshev_walk(primes)
    negative = diff < 0
    return int(odd[np.argmax(negative)]) if np.any(negative) else None


class StructureData(NamedTuple):
    """Dados prontos para o gráfico e a tabela da estrutura dos primos até ``n_max``."""

    n_max: int
    normalized: np.ndarray
    record_gap: np.ndarray
    record_start: np.ndarray
    moduli: tuple[int, ...]
    residue_classes: tuple[np.ndarray, ...]
    residue_deviation: tuple[np.ndarray, ...]
    walk_x: np.ndarray
    walk_d: np.ndarray


def structure_data(
    primes: np.ndarray,
    moduli: tuple[int, ...] = (3, 4, 8, 10),
    n_walk_points: int = 400,
    n_max: int | None = None,
) -> StructureData:
    """Reúne lacunas normalizadas, lacunas recordes, desvios de resíduos e o passeio de Chebyshev.

    Pré-condições: ``primes`` válido, com último primo >= 2657 e ao menos um primo >= 1000 com
        sucessor; ``moduli`` não vazio, inteiros >= 2; ``n_walk_points`` >= 2; ``n_max``
        (se dado) >= último primo e é o limite superior usado no passeio (padrão: último primo).
    Pós-condições: ``walk_x`` reúne até ``n_walk_points`` pontos distintos em escala logarítmica
        em [10, n_max], mais a primeira inversão de Chebyshev quando ocorrer.
        ``walk_d`` contém os valores de D(x) correspondentes.
    Invariantes: ``primes`` não é alterado. Erros: ValueError, TypeError.
    """
    arr = _require_primes(primes)
    last = int(arr[-1])
    if last < 2657:
        raise ValueError("primes deve ir pelo menos até 2657")
    limit = last if n_max is None else require_int_in_range(n_max, "n_max", min_value=last)
    if len(moduli) == 0:
        raise ValueError("moduli não pode ser vazio")
    classes, deviations = [], []
    for modulus in moduli:
        cls, counts = residue_class_counts(arr, modulus)
        classes.append(cls)
        deviations.append(class_relative_deviation(counts))
    gap, start = record_gaps(arr)
    odd, diff = chebyshev_walk(arr)
    xs = log_spaced_points(limit, n_walk_points)
    negative = diff < 0
    if negative.any():
        xs = np.union1d(xs, odd[np.argmax(negative)])
    index = np.searchsorted(odd, xs, side="right") - 1
    walk = np.where(index >= 0, diff[np.clip(index, 0, None)], 0)
    return StructureData(
        n_max=limit,
        normalized=normalized_gaps(arr),
        record_gap=gap,
        record_start=start,
        moduli=tuple(int(m) for m in moduli),
        residue_classes=tuple(classes),
        residue_deviation=tuple(deviations),
        walk_x=xs,
        walk_d=walk.astype(np.int64),
    )
