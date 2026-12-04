"""Contratos de trajectories.simulate_conditional_paths."""

import numpy as np
import pytest

from primos_prob.primes import primes_up_to
from primos_prob.theory import conditional_prime_probability
from primos_prob.trajectories import simulate_conditional_paths

N, K = 101, 25
POPULATION = np.arange(0, 101)
PRIMES = primes_up_to(100)


def _paths(n_rounds: int = 25, n_paths: int = 200, seed: int = 1) -> np.ndarray:
    return simulate_conditional_paths(
        POPULATION, PRIMES, n_rounds, n_paths, np.random.default_rng(seed)
    )


def test_shape_dtype_and_range() -> None:
    paths = _paths()
    assert paths.shape == (200, 25)
    assert paths.dtype == np.float64
    assert paths.min() >= 0.0 and paths.max() <= 1.0


def test_first_round_is_the_prime_density() -> None:
    assert np.allclose(_paths()[:, 0], K / N)
    assert _paths()[0, 0] == pytest.approx(conditional_prime_probability(N, K, 0, 0))


def test_paths_stay_between_the_extreme_scenarios() -> None:
    paths = _paths(n_paths=2000)
    r = np.arange(25)
    lower = (K - r) / (N - r)  # só saem primos
    upper = K / (N - r)  # só saem não primos
    assert np.all(paths >= lower - 1e-12) and np.all(paths <= upper + 1e-12)


def test_each_step_follows_the_conditional_rule() -> None:
    paths = _paths(n_paths=500)
    for r in range(24):
        primes_before = K - paths[:, r] * (N - r)  # b, recuperado da própria trajetória
        after_prime = (K - primes_before - 1) / (N - r - 1)
        after_nonprime = (K - primes_before) / (N - r - 1)
        step = paths[:, r + 1]
        assert np.all(np.isclose(step, after_prime) | np.isclose(step, after_nonprime))


def test_mean_stays_at_the_prime_density() -> None:
    paths = _paths(n_paths=20_000, seed=5)
    assert np.allclose(paths.mean(axis=0), K / N, atol=0.01)


def test_drawing_the_whole_population_ends_at_zero_or_one() -> None:
    paths = _paths(n_rounds=101, n_paths=300)
    assert set(np.unique(paths[:, -1])) <= {0.0, 1.0}


def test_works_across_chunks() -> None:
    paths = _paths(n_rounds=5, n_paths=30_000, seed=2)
    assert paths.shape == (30_000, 5)
    assert np.allclose(paths[:, 0], K / N)


def test_same_seed_is_reproducible() -> None:
    assert np.array_equal(_paths(seed=7), _paths(seed=7))
    assert not np.array_equal(_paths(seed=7), _paths(seed=8))


def test_inputs_are_not_modified() -> None:
    population, primes = POPULATION.copy(), PRIMES.copy()
    simulate_conditional_paths(population, primes, 10, 20, np.random.default_rng(3))
    assert np.array_equal(population, POPULATION) and np.array_equal(primes, PRIMES)


@pytest.mark.parametrize("bad_rng", [np.random, None, 42, np.random.RandomState(1)])
def test_rng_type_error(bad_rng: object) -> None:
    with pytest.raises(TypeError):
        simulate_conditional_paths(POPULATION, PRIMES, 10, 5, bad_rng)  # type: ignore[arg-type]


@pytest.mark.parametrize(("n_rounds", "n_paths"), [(0, 5), (102, 5), (-1, 5), (10, 0), (10, -3)])
def test_value_errors(n_rounds: int, n_paths: int) -> None:
    with pytest.raises(ValueError):
        simulate_conditional_paths(POPULATION, PRIMES, n_rounds, n_paths, np.random.default_rng(1))


def test_primes_outside_population_value_error() -> None:
    with pytest.raises(ValueError):
        simulate_conditional_paths(
            POPULATION, np.array([2, 3, 200]), 10, 5, np.random.default_rng(1)
        )


@pytest.mark.parametrize(("n_rounds", "n_paths"), [(True, 5), (10, True), (10.0, 5), (10, 5.0)])
def test_integer_type_errors(n_rounds: object, n_paths: object) -> None:
    with pytest.raises(TypeError):
        simulate_conditional_paths(
            POPULATION,
            PRIMES,
            n_rounds,
            n_paths,
            np.random.default_rng(1),  # type: ignore[arg-type]
        )
