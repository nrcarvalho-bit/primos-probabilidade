"""Primos: teste de primalidade e geração de números primos."""

from __future__ import annotations

import math

import numpy as np

from primos_prob._validation import require_int, require_int_in_range


def is_prime(n: int) -> bool:
    """Verifica se um número inteiro é primo usando divisão por tentativa.

    Pré-condições:
        n (int): Número inteiro a ser testado (não pode ser bool).

    Pós-condições:
        Retorna True se e somente se n >= 2 e n não possui divisores inteiros em 2..⌊√n⌋.

    Invariantes:
        Função pura (sem estado global nem I/O).

    Erros:
        TypeError: Se n não for int ou for do tipo bool.
    """
    val = require_int(n, "n")
    if val < 2:
        return False
    for divisor in range(2, math.isqrt(val) + 1):
        if val % divisor == 0:
            return False
    return True


def primes_up_to(n: int) -> np.ndarray:
    """Gera um array NumPy estritamente crescente com todos os números primos até n.

    Pré-condições:
        n (int): Limite superior inclusivo para busca de primos (n >= 0, não pode ser bool).

    Pós-condições:
        Retorna um np.ndarray (dtype int64) estritamente crescente com todos os primos <= n
        e nenhum número composto. Seu tamanho é exatamente π(n).

    Invariantes:
        Função pura (sem estado global nem I/O).

    Erros:
        TypeError: Se n não for int ou for do tipo bool.
        ValueError: Se n < 0.
    """
    val = require_int_in_range(n, "n", min_value=0)
    prime_list = [x for x in range(2, val + 1) if is_prime(x)]
    return np.array(prime_list, dtype=np.int64)

