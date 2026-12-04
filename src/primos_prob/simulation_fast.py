"""Simulações rápidas: versão vetorizada e amostragem direta da hipergeométrica.

Estas funções NÃO reproduzem, para a mesma semente, as contagens de
``simulation.simulate_prime_counts`` (o laço de referência do protótipo): consomem o gerador
aleatório de outra forma. Por isso são validadas estatisticamente (qui-quadrado contra a
hipergeométrica), e não por igualdade exata.
"""

from __future__ import annotations

import numpy as np

from primos_prob._sampling import CHUNK_ELEMENTS, prime_membership
from primos_prob._validation import require_generator, require_int_in_range


def simulate_prime_counts_vectorized(
    population: np.ndarray,
    primes: np.ndarray,
    n_draws: int,
    n_sims: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simula quantos primos saem em ``n_sims`` sorteios sem reposição, sem laço por simulação.

    Para cada simulação, atribui um número uniforme a cada elemento da população e escolhe os
    ``n_draws`` menores. TEOREMA: para escores contínuos, independentes e identicamente
    distribuídos, a ordem é uma permutação uniforme e a amostra é uniforme sem reposição.
    O gerador usa precisão finita, então empates são possíveis. A partição vetorizada
    usa tempo proporcional a n_sims vezes o tamanho da população após a validação.

    Pré-condições:
        population (np.ndarray): população finita, sem repetições.
        primes (np.ndarray): subconjunto de inteiros distintos de ``population``.
        n_draws (int): 1 <= n_draws <= len(population).
        n_sims (int): n_sims >= 1.
        rng (np.random.Generator): gerador recebido de fora (nunca criado aqui).

    Pós-condições:
        Array ``int64`` de forma ``(n_sims,)`` com valores em [0, n_draws]. Mesma distribuição
        que ``simulate_prime_counts``, mas sequência diferente para a mesma semente.

    Invariantes:
        ``population`` e ``primes`` não são alterados. A memória é limitada por blocos.

    Erros:
        TypeError: ``rng`` não é ``numpy.random.Generator``; ``n_draws`` ou ``n_sims`` não são
            ``int`` (ou são ``bool``).
        ValueError: ``n_draws`` ou ``n_sims`` fora da faixa; algum primo fora da população.
    """
    require_generator(rng)
    is_prime = prime_membership(population, primes)
    size = is_prime.size
    n_draws = require_int_in_range(n_draws, "n_draws", min_value=1, max_value=size)
    n_sims = require_int_in_range(n_sims, "n_sims", min_value=1)
    chunk = max(1, CHUNK_ELEMENTS // size)
    counts = np.empty(n_sims, dtype=np.int64)
    for start in range(0, n_sims, chunk):
        stop = min(start + chunk, n_sims)
        scores = rng.random((stop - start, size))
        chosen = np.argpartition(scores, n_draws - 1, axis=1)[:, :n_draws]
        counts[start:stop] = is_prime[chosen].sum(axis=1)
    return counts


def simulate_prime_counts_direct(
    n_total: int,
    n_primes: int,
    n_draws: int,
    n_sims: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sorteia diretamente da distribuição hipergeométrica (``rng.hypergeometric``).

    Não sorteia elementos: gera a contagem de primos já com a lei teórica. Serve como
    verificação independente das simulações por amostragem.

    Pré-condições:
        n_total (int): n_total >= 1. n_primes (int): 0 <= n_primes <= n_total.
        n_draws (int): 1 <= n_draws <= n_total. n_sims (int): n_sims >= 1.
        rng (np.random.Generator): gerador recebido de fora.

    Pós-condições:
        Array ``int64`` de forma ``(n_sims,)`` com valores em [0, min(n_draws, n_primes)].

    Invariantes:
        Função sem efeito além de avançar o estado de ``rng``.

    Erros:
        TypeError: ``rng`` inválido ou argumentos não inteiros (ou ``bool``).
        ValueError: argumentos fora das faixas.
    """
    require_generator(rng)
    n_total = require_int_in_range(n_total, "n_total", min_value=1)
    n_primes = require_int_in_range(n_primes, "n_primes", min_value=0, max_value=n_total)
    n_draws = require_int_in_range(n_draws, "n_draws", min_value=1, max_value=n_total)
    n_sims = require_int_in_range(n_sims, "n_sims", min_value=1)
    return rng.hypergeometric(n_primes, n_total - n_primes, n_draws, size=n_sims).astype(np.int64)
