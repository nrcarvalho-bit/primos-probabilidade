"""Teoria: hipergeométrica, binomial e aproximações assintóticas."""

from __future__ import annotations

import math

from primos_prob._validation import require_int, require_int_in_range


def hypergeom_pmf(k: int, N: int, K: int, n: int) -> float:
    """Calcula a função de massa de probabilidade (PMF) da distribuição hipergeométrica.

    TEOREMA: uma amostra uniforme sem reposição tem massa
    C(K, k) C(N - K, n - k) / C(N, n). As combinações são inteiras exatas; a única
    divisão produz float64 e massas muito pequenas podem arredondar para zero.
    O custo aumenta com o número de fatores e o tamanho em bits das combinações.

    Pré-condições:
        k (int): Número de sucessos na amostra (0 <= k <= n).
        N (int): Tamanho total da população (N >= 0).
        K (int): Número total de sucessos na população (0 <= K <= N).
        n (int): Tamanho da amostra (0 <= n <= N).
        Todos os parâmetros devem ser inteiros e não booleanos.

    Pós-condições:
        Retorna a probabilidade P(X = k) em [0, 1]. Se k estiver fora do suporte
        (k > K ou n - k > N - K), retorna 0.0. A soma é 1 a menos de arredondamento.

    Invariantes:
        Função pura (sem estado global nem I/O).

    Erros:
        TypeError: Se algum parâmetro não for int ou for do tipo bool.
        ValueError: Se 0 <= K <= N, 0 <= n <= N ou 0 <= k <= n forem violados.
    """
    val_k = require_int(k, "k")
    val_N = require_int(N, "N")
    val_K = require_int(K, "K")
    val_n = require_int(n, "n")

    if val_N < 0:
        raise ValueError(f"O parâmetro 'N' deve ser não negativo (>= 0), recebido {val_N}.")
    if not (0 <= val_K <= val_N):
        raise ValueError(
            f"O parâmetro 'K' deve estar no intervalo [0, N={val_N}], recebido {val_K}."
        )
    if not (0 <= val_n <= val_N):
        raise ValueError(
            f"O parâmetro 'n' deve estar no intervalo [0, N={val_N}], recebido {val_n}."
        )
    if not (0 <= val_k <= val_n):
        raise ValueError(
            f"O parâmetro 'k' deve estar no intervalo [0, n={val_n}], recebido {val_k}."
        )

    if val_k > val_K or val_n - val_k > val_N - val_K:
        return 0.0
    comb_total = math.comb(val_N, val_n)

    comb_success = math.comb(val_K, val_k)
    comb_failure = math.comb(val_N - val_K, val_n - val_k)

    return float((comb_success * comb_failure) / comb_total)


def hypergeom_mean(N: int, K: int, n: int) -> float:
    """Calcula o valor esperado (média) de uma distribuição hipergeométrica E[X] = n * K / N.

    Pré-condições:
        N (int): Tamanho total da população (N >= 1).
        K (int): Número de sucessos na população (0 <= K <= N).
        n (int): Tamanho da amostra (0 <= n <= N).
        Todos os parâmetros devem ser inteiros e não booleanos.

    Pós-condições:
        Retorna a média esperada E[X] como float em [0, min(n, K)].

    Invariantes:
        Função pura (sem estado global nem I/O).

    Erros:
        TypeError: Se algum parâmetro não for int ou for do tipo bool.
        ValueError: Se N < 1, 0 <= K <= N ou 0 <= n <= N forem violados.
    """
    val_N = require_int_in_range(N, "N", min_value=1)
    val_K = require_int_in_range(K, "K", min_value=0, max_value=val_N)
    val_n = require_int_in_range(n, "n", min_value=0, max_value=val_N)

    return float(val_n * val_K / val_N)


def conditional_prime_probability(N: int, K: int, n_drawn: int, primes_drawn: int) -> float:
    """Calcula a probabilidade condicional de sortear um número primo na próxima retirada.

    TEOREMA: em amostragem uniforme sem reposição, a massa condicional é
    (K - primes_drawn) / (N - n_drawn), a razão entre sucessos e elementos restantes.

    Pré-condições:
        N (int): Tamanho total da população inicial (N >= 1).
        K (int): Número total de primos na população inicial (0 <= K <= N).
        n_drawn (int): Quantidade de elementos já sorteados (0 <= n_drawn < N).
        primes_drawn (int): Quantidade de primos já sorteados
            (0 <= primes_drawn <= min(n_drawn, K) e n_drawn - primes_drawn <= N - K).
        Todos os parâmetros devem ser inteiros e não booleanos.

    Pós-condições:
        Retorna a probabilidade condicional em [0, 1].

    Invariantes:
        Função pura (sem estado global nem I/O).

    Erros:
        TypeError: Se algum parâmetro não for int ou for do tipo bool.
        ValueError: Se as pré-condições de intervalo ou consistência de contagens falharem.
    """
    val_N = require_int_in_range(N, "N", min_value=1)
    val_K = require_int_in_range(K, "K", min_value=0, max_value=val_N)
    val_n_drawn = require_int_in_range(n_drawn, "n_drawn", min_value=0, max_value=val_N - 1)
    val_primes_drawn = require_int(primes_drawn, "primes_drawn")

    max_primes_possible = min(val_n_drawn, val_K)
    if not (0 <= val_primes_drawn <= max_primes_possible):
        raise ValueError(
            f"O parâmetro 'primes_drawn' deve estar em [0, min(n_drawn={val_n_drawn}, "
            f"K={val_K})], recebido {val_primes_drawn}."
        )

    non_primes_drawn = val_n_drawn - val_primes_drawn
    max_non_primes_possible = val_N - val_K
    if non_primes_drawn > max_non_primes_possible:
        raise ValueError(
            f"Quantidade de não-primos sorteados ({non_primes_drawn}) excede o total na "
            f"população ({max_non_primes_possible})."
        )

    return float((val_K - val_primes_drawn) / (val_N - val_n_drawn))
