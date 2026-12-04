"""Contratos das simulações rápidas (vetorizada e direta) e validação estatística."""

import numpy as np
import pytest

from primos_prob.primes import primes_up_to
from primos_prob.simulation_fast import (
    simulate_prime_counts_direct,
    simulate_prime_counts_vectorized,
)
from primos_prob.stats import chi_square_gof, hypergeom_variance
from primos_prob.theory import hypergeom_mean, hypergeom_pmf

N, K, N_DRAWS = 101, 25, 10
POPULATION = np.arange(0, 101)
PRIMES = primes_up_to(100)


def _vectorized(n_sims: int = 500, seed: int = 1, n_draws: int = N_DRAWS) -> np.ndarray:
    return simulate_prime_counts_vectorized(
        POPULATION, PRIMES, n_draws, n_sims, np.random.default_rng(seed)
    )


def _direct(n_sims: int = 500, seed: int = 1) -> np.ndarray:
    return simulate_prime_counts_direct(N, K, N_DRAWS, n_sims, np.random.default_rng(seed))


def _theoretical_probabilities() -> list[float]:
    return [hypergeom_pmf(k, N, K, N_DRAWS) for k in range(N_DRAWS + 1)]


@pytest.mark.parametrize("simulate", [_vectorized, _direct])
def test_shape_dtype_and_range(simulate) -> None:
    counts = simulate()
    assert counts.shape == (500,)
    assert counts.dtype == np.int64
    assert counts.min() >= 0 and counts.max() <= N_DRAWS


@pytest.mark.parametrize("simulate", [_vectorized, _direct])
def test_same_seed_is_reproducible(simulate) -> None:
    assert simulate(seed=7).tolist() == simulate(seed=7).tolist()
    assert simulate(seed=7).tolist() != simulate(seed=8).tolist()


def test_vectorized_inputs_are_not_modified() -> None:
    population, primes = POPULATION.copy(), PRIMES.copy()
    simulate_prime_counts_vectorized(population, primes, 10, 50, np.random.default_rng(3))
    assert np.array_equal(population, POPULATION) and np.array_equal(primes, PRIMES)


def test_vectorized_drawing_whole_population_gives_all_primes() -> None:
    counts = _vectorized(n_sims=5, n_draws=101)
    assert counts.tolist() == [K] * 5


def test_vectorized_single_draw_is_a_bernoulli_of_density() -> None:
    counts = _vectorized(n_sims=20_000, seed=3, n_draws=1)
    assert set(np.unique(counts)) <= {0, 1}
    assert counts.mean() == pytest.approx(K / N, abs=0.01)


def test_vectorized_works_across_chunks() -> None:
    counts = _vectorized(n_sims=60_000, seed=5)
    assert counts.shape == (60_000,)
    assert counts.mean() == pytest.approx(hypergeom_mean(N, K, N_DRAWS), abs=0.03)


@pytest.mark.parametrize("simulate", [_vectorized, _direct])
def test_distribution_matches_hypergeometric(simulate) -> None:
    counts = simulate(n_sims=100_000, seed=42)
    observed = np.bincount(counts, minlength=N_DRAWS + 1)
    result = chi_square_gof(observed, _theoretical_probabilities())
    assert result.p_value > 0.001
    assert counts.mean() == pytest.approx(hypergeom_mean(N, K, N_DRAWS), abs=0.02)
    assert counts.var(ddof=1) == pytest.approx(hypergeom_variance(N, K, N_DRAWS), rel=0.03)


def test_chi_square_detects_a_wrong_model() -> None:
    wrong = np.random.default_rng(0).binomial(N_DRAWS, K / N, size=100_000)
    observed = np.bincount(wrong, minlength=N_DRAWS + 1)
    assert chi_square_gof(observed, _theoretical_probabilities()).p_value < 1e-6


@pytest.mark.parametrize("bad_rng", [np.random, None, 42, np.random.RandomState(1)])
def test_rng_type_error(bad_rng: object) -> None:
    with pytest.raises(TypeError):
        simulate_prime_counts_vectorized(POPULATION, PRIMES, 10, 5, bad_rng)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        simulate_prime_counts_direct(N, K, 10, 5, bad_rng)  # type: ignore[arg-type]


@pytest.mark.parametrize(("n_draws", "n_sims"), [(0, 5), (102, 5), (-1, 5), (10, 0), (10, -3)])
def test_vectorized_value_errors(n_draws: int, n_sims: int) -> None:
    with pytest.raises(ValueError):
        simulate_prime_counts_vectorized(
            POPULATION, PRIMES, n_draws, n_sims, np.random.default_rng(1)
        )


def test_vectorized_primes_outside_population_value_error() -> None:
    with pytest.raises(ValueError):
        simulate_prime_counts_vectorized(
            POPULATION, np.array([2, 3, 200]), 10, 5, np.random.default_rng(1)
        )


@pytest.mark.parametrize(
    ("n_total", "n_primes", "n_draws", "n_sims"),
    [
        (0, 0, 1, 5),
        (101, 102, 10, 5),
        (101, -1, 10, 5),
        (101, 25, 0, 5),
        (101, 25, 102, 5),
        (101, 25, 10, 0),
    ],
)
def test_direct_value_errors(n_total: int, n_primes: int, n_draws: int, n_sims: int) -> None:
    with pytest.raises(ValueError):
        simulate_prime_counts_direct(n_total, n_primes, n_draws, n_sims, np.random.default_rng(1))


@pytest.mark.parametrize("bad", [True, 10.0, "10", None])
def test_integer_type_errors(bad: object) -> None:
    with pytest.raises(TypeError):
        simulate_prime_counts_vectorized(
            POPULATION,
            PRIMES,
            bad,
            5,
            np.random.default_rng(1),  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError):
        simulate_prime_counts_direct(
            N,
            K,
            10,
            bad,
            np.random.default_rng(1),  # type: ignore[arg-type]
        )
