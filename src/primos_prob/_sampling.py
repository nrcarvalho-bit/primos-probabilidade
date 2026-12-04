"""Contratos comuns aos simuladores que amostram uma população explícita."""

from __future__ import annotations

import numpy as np

from primos_prob._validation import require_integer_vector

CHUNK_ELEMENTS = 2_000_000


def prime_membership(population: object, primes: object) -> np.ndarray:
    """Retorna uma máscara de pertencimento ao subconjunto na ordem da população.

    As entradas devem ser vetores 1D de inteiros distintos, com primes contido em
    population. A máscara booleana tem comprimento igual ao da população. As entradas
    permanecem intactas. Tipo inválido causa TypeError; forma ou conjunto inválido,
    ValueError. A ordenação para detectar duplicatas custa O(N log N + K log K).
    """
    population = require_integer_vector(population, "population")
    primes = require_integer_vector(primes, "primes")
    if np.unique(population).size != population.size:
        raise ValueError("population deve conter elementos distintos")
    if np.unique(primes).size != primes.size:
        raise ValueError("primes deve conter elementos distintos")
    if not primes.size:
        return np.zeros(population.size, dtype=bool)

    if np.result_type(population, primes).kind not in "iu":
        population = population.astype(object, copy=False)
        primes = primes.astype(object, copy=False)
    membership = np.isin(population, primes)
    if np.count_nonzero(membership) != primes.size:
        raise ValueError("primes contém elementos que não pertencem a population")
    return membership
