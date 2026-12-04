"""Contratos e propriedades compartilhados pelas simulações baseadas em população."""

from collections.abc import Callable
from copy import deepcopy

import numpy as np
import pytest

from primos_prob.simulation import simulate_prime_counts
from primos_prob.simulation_fast import simulate_prime_counts_vectorized
from primos_prob.trajectories import simulate_conditional_paths


@pytest.mark.parametrize(
    "simulate",
    [simulate_prime_counts, simulate_prime_counts_vectorized, simulate_conditional_paths],
)
@pytest.mark.parametrize(
    ("population", "primes", "error"),
    [
        ([1, True, 3], [3], TypeError),
        ([1, 2, 2], [2], ValueError),
        ([1, 2, 3], [2, 2], ValueError),
        ([[1, 2, 3]], [2], ValueError),
        ([1, 2, 3], [2.0], TypeError),
        ([1, 2, 3], [5], ValueError),
    ],
)
def test_invalid_sample_does_not_consume_rng(
    simulate: Callable[..., np.ndarray],
    population: list,
    primes: list,
    error: type[Exception],
) -> None:
    rng = np.random.default_rng(42)
    state = deepcopy(rng.bit_generator.state)
    with pytest.raises(error):
        simulate(population, primes, 2, 10, rng)
    assert rng.bit_generator.state == state


@pytest.mark.parametrize("simulate", [simulate_prime_counts, simulate_prime_counts_vectorized])
def test_full_sample_preserves_exact_integer_membership(
    simulate: Callable[..., np.ndarray],
) -> None:
    population = np.array([2**63 - 2, 2**63 - 1], dtype=np.int64)
    primes = np.array([2**63 - 1], dtype=np.uint64)
    result = simulate(population, primes, 2, 5, np.random.default_rng(42))
    np.testing.assert_array_equal(result, np.ones(5, dtype=np.int64))
