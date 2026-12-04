"""Contratos de simulation.simulate_prime_counts."""

import numpy as np
import pytest

from primos_prob.primes import primes_up_to
from primos_prob.simulation import simulate_prime_counts

POPULATION = np.arange(0, 101)
PRIMES = primes_up_to(100)


def _run(n_draws: int = 10, n_sims: int = 500, seed: int = 1) -> np.ndarray:
    return simulate_prime_counts(POPULATION, PRIMES, n_draws, n_sims, np.random.default_rng(seed))


def test_shape_dtype_and_range() -> None:
    counts = _run()
    assert counts.shape == (500,)
    assert np.issubdtype(counts.dtype, np.integer)
    assert counts.min() >= 0 and counts.max() <= 10


def test_same_seed_is_reproducible_and_other_seed_differs() -> None:
    assert _run(seed=7).tolist() == _run(seed=7).tolist()
    assert _run(seed=7).tolist() != _run(seed=8).tolist()


def test_inputs_are_not_modified() -> None:
    population, primes = POPULATION.copy(), PRIMES.copy()
    simulate_prime_counts(population, primes, 10, 50, np.random.default_rng(3))
    assert np.array_equal(population, POPULATION)
    assert np.array_equal(primes, PRIMES)


def test_rng_is_consumed_from_argument() -> None:
    rng = np.random.default_rng(5)
    before = rng.bit_generator.state
    simulate_prime_counts(POPULATION, PRIMES, 10, 5, rng)
    assert rng.bit_generator.state != before


def test_drawing_whole_population_gives_all_primes() -> None:
    counts = simulate_prime_counts(POPULATION, PRIMES, 101, 5, np.random.default_rng(0))
    assert counts.tolist() == [25] * 5


def test_sample_mean_is_close_to_theory() -> None:
    counts = _run(n_sims=2000, seed=11)
    assert counts.mean() == pytest.approx(10 * 25 / 101, abs=0.15)


@pytest.mark.parametrize("bad_rng", [np.random, None, 42, np.random.RandomState(1)])
def test_rng_type_error(bad_rng: object) -> None:
    with pytest.raises(TypeError):
        simulate_prime_counts(POPULATION, PRIMES, 10, 5, bad_rng)  # type: ignore[arg-type]


@pytest.mark.parametrize(("n_draws", "n_sims"), [(0, 5), (102, 5), (-1, 5), (10, 0), (10, -3)])
def test_value_errors(n_draws: int, n_sims: int) -> None:
    with pytest.raises(ValueError):
        simulate_prime_counts(POPULATION, PRIMES, n_draws, n_sims, np.random.default_rng(1))


@pytest.mark.parametrize(("n_draws", "n_sims"), [(True, 5), (10, True), (10.0, 5), (10, 5.0)])
def test_integer_type_errors(n_draws: object, n_sims: object) -> None:
    with pytest.raises(TypeError):
        simulate_prime_counts(
            POPULATION,
            PRIMES,
            n_draws,
            n_sims,
            np.random.default_rng(1),  # type: ignore[arg-type]
        )


def test_primes_outside_population_value_error() -> None:
    with pytest.raises(ValueError):
        simulate_prime_counts(POPULATION, np.array([2, 3, 200]), 10, 5, np.random.default_rng(1))
