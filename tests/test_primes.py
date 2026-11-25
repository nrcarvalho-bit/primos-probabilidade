"""Contratos de primos.is_prime e primos.primes_up_to."""

import numpy as np
import pytest

from primos_prob.primes import is_prime, primes_up_to

# Valores conhecidos de pi(10^k) (OEIS A006880)
PI_10K = {2: 25, 3: 168, 4: 1229, 5: 9592}


def _sieve(n: int) -> list[int]:
    """Crivo independente, usado só para comparação."""
    flags = [True] * (n + 1)
    flags[0:2] = [False] * min(2, n + 1)
    for i in range(2, int(n**0.5) + 1):
        if flags[i]:
            for j in range(i * i, n + 1, i):
                flags[j] = False
    return [i for i, ok in enumerate(flags) if ok]


@pytest.mark.parametrize("n", [2, 3, 5, 97, 7919])
def test_is_prime_true(n: int) -> None:
    assert is_prime(n) is True


@pytest.mark.parametrize("n", [-7, 0, 1, 4, 9, 91, 100, 7917])
def test_is_prime_false(n: int) -> None:
    assert is_prime(n) is False


@pytest.mark.parametrize("bad", [True, False, 3.0, "7", None])
def test_is_prime_type_error(bad: object) -> None:
    with pytest.raises(TypeError):
        is_prime(bad)  # type: ignore[arg-type]


def test_primes_up_to_100() -> None:
    result = primes_up_to(100)
    assert len(result) == 25
    assert result.dtype == np.int64
    assert result[0] == 2 and result[-1] == 97


def test_primes_up_to_is_strictly_increasing_and_all_prime() -> None:
    result = primes_up_to(500)
    assert np.all(np.diff(result) > 0)
    assert all(is_prime(int(p)) for p in result)


@pytest.mark.parametrize("n", [0, 1])
def test_primes_up_to_empty(n: int) -> None:
    result = primes_up_to(n)
    assert result.shape == (0,)
    assert result.dtype == np.int64


def test_primes_up_to_includes_limit_when_prime() -> None:
    assert primes_up_to(2).tolist() == [2]
    assert primes_up_to(97)[-1] == 97
    assert primes_up_to(96)[-1] == 89


def test_primes_up_to_matches_independent_sieve() -> None:
    assert primes_up_to(2000).tolist() == _sieve(2000)


@pytest.mark.parametrize(("exp", "expected"), sorted(PI_10K.items()))
def test_prime_counting_function_known_values(exp: int, expected: int) -> None:
    assert len(primes_up_to(10**exp)) == expected


def test_primes_up_to_value_errors_and_type_errors() -> None:
    with pytest.raises(ValueError):
        primes_up_to(-1)
    for bad in (True, 10.0, "10", None):
        with pytest.raises(TypeError):
            primes_up_to(bad)  # type: ignore[arg-type]


def test_primes_up_to_is_deterministic() -> None:
    assert primes_up_to(300).tolist() == primes_up_to(300).tolist()
