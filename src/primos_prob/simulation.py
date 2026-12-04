"""Simulação de Monte Carlo para amostragem de números primos."""

from __future__ import annotations

import numpy as np

from primos_prob._sampling import prime_membership
from primos_prob._validation import require_generator, require_int_in_range


def simulate_prime_counts(
    population: np.ndarray | list[int] | tuple[int, ...],
    primes: np.ndarray | list[int] | tuple[int, ...],
    n_draws: int,
    n_sims: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simula contagens de números primos sorteados sem reposição via Monte Carlo.

    Pré-condições:
        population (array-like): Vetor 1D de inteiros distintos (espaço amostral).
        primes (array-like): Vetor 1D de inteiros distintos pertencentes à população.
        n_draws (int): Elementos sorteados por iteração (1 <= n_draws <= len(population)).
        n_sims (int): Número total de simulações (n_sims >= 1).
        rng (np.random.Generator): Gerador de números aleatórios do NumPy.

    Pós-condições:
        Retorna um np.ndarray de inteiros (int64) com tamanho `n_sims`, onde cada
        elemento está no intervalo [0, n_draws], representando a quantidade de
        primos sorteados naquela simulação.

    Invariantes:
        Não altera os vetores. Avança apenas o gerador recebido.

    Erros:
        TypeError: Se `rng` não for `np.random.Generator`, ou se `n_draws` / `n_sims`
            ou elementos dos vetores não forem inteiros.
        ValueError: Se `1 <= n_draws <= len(population)` ou `n_sims >= 1` forem violados,
            vetores forem inválidos ou algum primo não pertencer à população.
    """
    require_generator(rng)
    membership = prime_membership(population, primes)
    n_draws = require_int_in_range(n_draws, "n_draws", min_value=1, max_value=membership.size)
    n_sims = require_int_in_range(n_sims, "n_sims", min_value=1)

    counts = np.empty(n_sims, dtype=np.int64)
    for i in range(n_sims):
        indices = rng.choice(membership.size, size=n_draws, replace=False)
        counts[i] = np.count_nonzero(membership[indices])
    return counts
