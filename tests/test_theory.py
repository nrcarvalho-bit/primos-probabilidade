"""Contratos de teoria: hipergeométrica e probabilidade condicional."""

import math

import pytest

from primos_prob.theory import (
    conditional_prime_probability,
    hypergeom_mean,
    hypergeom_pmf,
)

N, K, N_DRAWS = 101, 25, 10


def test_pmf_known_values() -> None:
    assert hypergeom_pmf(0, N, K, N_DRAWS) == pytest.approx(0.0496825, abs=1e-7)
    expected = math.comb(25, 10) / math.comb(101, 10)
    assert hypergeom_pmf(10, N, K, N_DRAWS) == pytest.approx(expected, rel=1e-12)
    assert hypergeom_pmf(10, N, K, N_DRAWS) == pytest.approx(1.70e-7, rel=0.01)


def test_pmf_sums_to_one_and_is_a_probability() -> None:
    values = [hypergeom_pmf(k, N, K, N_DRAWS) for k in range(N_DRAWS + 1)]
    assert sum(values) == pytest.approx(1.0, abs=1e-12)
    assert all(0.0 <= v <= 1.0 for v in values)


def test_pmf_mean_matches_closed_form() -> None:
    mean = sum(k * hypergeom_pmf(k, N, K, N_DRAWS) for k in range(N_DRAWS + 1))
    assert mean == pytest.approx(hypergeom_mean(N, K, N_DRAWS), rel=1e-12)


@pytest.mark.parametrize(
    ("k", "n_total", "n_succ", "n_draws"), [(30, 101, 25, 40), (0, 101, 25, 90)]
)
def test_pmf_is_zero_outside_support(k: int, n_total: int, n_succ: int, n_draws: int) -> None:
    assert hypergeom_pmf(k, n_total, n_succ, n_draws) == 0.0


@pytest.mark.parametrize(
    "args",
    [
        (-1, 101, 25, 10),
        (11, 101, 25, 10),
        (0, 101, 102, 10),
        (0, 101, 25, 102),
        (0, 101, -1, 10),
        (0, 101, 25, -1),
        (0, -5, 0, 0),
    ],
)
def test_pmf_value_errors(args: tuple[int, int, int, int]) -> None:
    with pytest.raises(ValueError):
        hypergeom_pmf(*args)


@pytest.mark.parametrize("bad", [True, 2.0, "2", None])
def test_pmf_type_errors(bad: object) -> None:
    for position in range(4):
        args: list[object] = [2, 101, 25, 10]
        args[position] = bad
        with pytest.raises(TypeError):
            hypergeom_pmf(*args)  # type: ignore[arg-type]


def test_mean_value_and_errors() -> None:
    assert hypergeom_mean(101, 25, 10) == pytest.approx(2.4752475, abs=1e-7)
    for args in [(0, 0, 0), (101, 102, 10), (101, -1, 10), (101, 25, 102), (101, 25, -1)]:
        with pytest.raises(ValueError):
            hypergeom_mean(*args)
    with pytest.raises(TypeError):
        hypergeom_mean(101.0, 25, 10)  # type: ignore[arg-type]


def test_conditional_probability_values() -> None:
    assert conditional_prime_probability(101, 25, 0, 0) == pytest.approx(25 / 101)
    assert conditional_prime_probability(101, 25, 1, 1) == pytest.approx(24 / 100)
    assert conditional_prime_probability(101, 25, 1, 0) == pytest.approx(25 / 100)


def test_conditional_probability_stays_in_unit_interval() -> None:
    for drawn in range(26):
        for primes in range(drawn + 1):
            if drawn - primes <= N - K:
                assert 0.0 <= conditional_prime_probability(N, K, drawn, primes) <= 1.0


@pytest.mark.parametrize(
    "args",
    [
        (101, 25, 90, 0),
        (101, 25, 5, 6),
        (101, 25, 101, 0),
        (101, 25, -1, 0),
        (101, 25, 5, -1),
        (101, 102, 5, 0),
        (0, 0, 0, 0),
        (101, 25, 30, 26),
    ],
)
def test_conditional_probability_value_errors(args: tuple[int, int, int, int]) -> None:
    with pytest.raises(ValueError):
        conditional_prime_probability(*args)


def test_conditional_probability_type_error() -> None:
    with pytest.raises(TypeError):
        conditional_prime_probability(101, 25, True, 0)  # type: ignore[arg-type]


def test_hypergeometric_complement_symmetry() -> None:
    for k in range(51):
        assert hypergeom_pmf(k, 120, 42, 50) == hypergeom_pmf(50 - k, 120, 78, 50)
