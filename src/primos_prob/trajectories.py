"""Trajetórias da probabilidade condicional de sair primo, em sorteios sem reposição."""

from __future__ import annotations

import numpy as np

from primos_prob._sampling import CHUNK_ELEMENTS, prime_membership
from primos_prob._validation import require_generator, require_int_in_range


def simulate_conditional_paths(
    population: np.ndarray,
    primes: np.ndarray,
    n_rounds: int,
    n_paths: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simula trajetórias de P(próxima retirada ser primo | retiradas anteriores).

    TEOREMA: dados N elementos distintos de uma população com K primos e b primos
    observados nas primeiras r - 1 retiradas uniformes sem reposição, a próxima retirada
    é prima com probabilidade (K - b) / (N - r + 1).
    Cada trajetória ordena escores pseudoaleatórios em precisão finita e acompanha a
    probabilidade condicional (K - b) / (N - (r - 1)), em que b é o número de primos já
    sorteados nas r - 1 retiradas anteriores, K o total de primos e N o tamanho da população.
    Ordenar os escores custa tipicamente O(n_paths * N log N). A matriz de retorno ocupa
    O(n_paths * n_rounds). Os empates são possíveis e a divisão final usa float64.

    Pré-condições:
        population (np.ndarray): população finita, sem repetições.
        primes (np.ndarray): subconjunto de inteiros distintos de ``population``.
        n_rounds (int): 1 <= n_rounds <= len(population).
        n_paths (int): n_paths >= 1.
        rng (np.random.Generator): gerador recebido de fora (nunca criado aqui).

    Pós-condições:
        Array ``float64`` de forma ``(n_paths, n_rounds)`` com valores em [0, 1] (FRAÇÃO, não %).
        A primeira coluna vale K/N em todas as trajetórias. Cada passo seguinte vai para
        (K - b - 1)/(N - r) (saiu primo) ou (K - b)/(N - r) (saiu não primo).

    Invariantes:
        ``population`` e ``primes`` não são alterados. A memória é limitada por blocos.

    Erros:
        TypeError: ``rng`` não é ``numpy.random.Generator``; ``n_rounds`` ou ``n_paths`` não
            são ``int`` (ou são ``bool``).
        ValueError: ``n_rounds`` ou ``n_paths`` fora da faixa; algum primo fora da população.
    """
    require_generator(rng)
    is_prime = prime_membership(population, primes)
    size = is_prime.size
    n_rounds = require_int_in_range(n_rounds, "n_rounds", min_value=1, max_value=size)
    n_paths = require_int_in_range(n_paths, "n_paths", min_value=1)
    n_primes = int(is_prime.sum())
    remaining = size - np.arange(n_rounds)  # N - (r - 1) para r = 1..n_rounds
    chunk = max(1, CHUNK_ELEMENTS // size)
    paths = np.empty((n_paths, n_rounds), dtype=np.float64)
    for start in range(0, n_paths, chunk):
        stop = min(start + chunk, n_paths)
        order = np.argsort(rng.random((stop - start, size)), axis=1)[:, :n_rounds]
        drawn = is_prime[order].astype(np.int64)
        primes_before = np.cumsum(drawn, axis=1) - drawn
        paths[start:stop] = (n_primes - primes_before) / remaining
    return paths
