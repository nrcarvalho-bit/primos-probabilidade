"""Simulação de Monte Carlo para amostragem de números primos."""

from __future__ import annotations

import numpy as np

from primos_prob._validation import require_int_in_range


def simulate_prime_counts(
    population: np.ndarray | list[int] | tuple[int, ...],
    primes: np.ndarray | list[int] | tuple[int, ...],
    n_draws: int,
    n_sims: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simula contagens de números primos sorteados sem reposição via Monte Carlo.

    Pré-condições:
        population (array-like): Conjunto total de números (espaço amostral).
        primes (array-like): Conjunto de números primos pertencentes à população.
        n_draws (int): Elementos sorteados por iteração (1 <= n_draws <= len(population)).
        n_sims (int): Número total de simulações (n_sims >= 1).
        rng (np.random.Generator): Gerador de números aleatórios do NumPy.

    Pós-condições:
        Retorna um np.ndarray de inteiros (int64) com tamanho `n_sims`, onde cada
        elemento está no intervalo [0, n_draws], representando a quantidade de
        primos sorteados naquela simulação.

    Invariantes:
        Função pura quanto aos dados de entrada: não altera `population` nem `primes`.

    Erros:
        TypeError: Se `rng` não for `np.random.Generator`, ou se `n_draws` / `n_sims`
            não forem inteiros.
        ValueError: Se `1 <= n_draws <= len(population)` ou `n_sims >= 1` forem violados,
            ou se algum elemento de `primes` não pertencer à `population`.
    """
    if not isinstance(rng, np.random.Generator):
        msg = f"'rng' deve ser numpy.random.Generator, recebido {type(rng).__name__}."
        raise TypeError(msg)

    pop_arr = np.asarray(population)
    primes_arr = np.asarray(primes)

    n_draws_val = require_int_in_range(
        n_draws, "n_draws", min_value=1, max_value=len(pop_arr)
    )
    n_sims_val = require_int_in_range(n_sims, "n_sims", min_value=1)

    if not np.isin(primes_arr, pop_arr).all():
        raise ValueError("Todos os elementos em 'primes' devem pertencer à 'population'.")

    counts = np.empty(n_sims_val, dtype=np.int64)
    for i in range(n_sims_val):
        sample = rng.choice(pop_arr, size=n_draws_val, replace=False)
        counts[i] = np.sum(np.isin(sample, primes_arr))

    return counts
